<#
.SYNOPSIS
    把 BGE-M3 服务注册为 Windows 计划任务，开机登录后自动启动。

.DESCRIPTION
    注册一个任务 BGE-M3，在 :11555 上同时提供：
      REST      /embed /search /index ... + OpenAI 兼容 /v1/embeddings
      MCP       /mcp  （streamable-http，给局域网 agent 用）

    **必须单进程**：2GB 显存装不下两份模型（每份 1.09GB）。拆成两个服务时
    显存占到 1867/2048MB 触发溢出，MCP 检索从 155ms 掉到 4 秒。
    （本机 agent 用 stdio 接入，由客户端自己拉起进程，不需要常驻任务）

    用登录触发而不是开机触发：GeForce 卡在 WDDM 下由 session 0 的服务访问 CUDA
    并不可靠，跑在用户会话里最稳。代价是需要该用户登录一次。

    另挂一个每 5 分钟重复的触发器兜底：登录触发只在登录那一刻生效，进程中途被杀
    就一直停到下次登录，任务自带的"失败重启"也不管。
    实例在跑时 IgnoreNew 忽略触发，进程没了才补拉，最多断 5 分钟。
    要长时间停服务：管理员 PowerShell 里先 Disable-ScheduledTask BGE-M3，再 Stop-ScheduledTask
    （任务是管理员会话注册的，普通会话无权改）。

.PARAMETER Uninstall
    删除这两个计划任务。

.PARAMETER Status
    查看任务状态和端口监听情况。

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File install_autostart.ps1
    powershell -ExecutionPolicy Bypass -File install_autostart.ps1 -Status
    powershell -ExecutionPolicy Bypass -File install_autostart.ps1 -Uninstall
#>
[CmdletBinding()]
param(
    [switch]$Uninstall,
    [switch]$Status
)

$ErrorActionPreference = "Stop"

$Root      = $PSScriptRoot
$PythonW   = Join-Path $Root ".venv\Scripts\pythonw.exe"
$LogDir    = Join-Path $Root "logs"
$TaskName  = "BGE-M3"
# 旧版本注册过的两个任务，安装时一并清掉
$LegacyTasks = @("BGE-M3 REST", "BGE-M3 MCP")

function Test-Admin {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    (New-Object Security.Principal.WindowsPrincipal $id).IsInRole(
        [Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Show-Status {
    Write-Host "`n计划任务：" -ForegroundColor Cyan
    foreach ($n in @($TaskName) + $LegacyTasks) {
        $t = Get-ScheduledTask -TaskName $n -ErrorAction SilentlyContinue
        if ($t) {
            $i = Get-ScheduledTaskInfo -TaskName $n
            "  {0,-14} {1,-10} 上次运行 {2}  结果 {3}" -f `
                $n, $t.State, $i.LastRunTime, $i.LastTaskResult
        } else {
            "  {0,-14} 未注册" -f $n
        }
    }
    Write-Host "`n端口监听：" -ForegroundColor Cyan
    $c = Get-NetTCPConnection -LocalPort 11555 -State Listen -ErrorAction SilentlyContinue
    if ($c) {
        "  11555  监听中 (PID {0})   REST + MCP 同端口" -f $c[0].OwningProcess
        try {
            $h = Invoke-RestMethod "http://127.0.0.1:11555/health" -TimeoutSec 5
            "         设备 {0}/{1}  显存 {2} MB" -f $h.device, $h.dtype, $h.gpu_mem_allocated_mb
        } catch { "         健康检查失败：$($_.Exception.Message)" }
    } else { "  11555  未监听" }
    Write-Host "`n日志：$LogDir" -ForegroundColor Cyan
    if (Test-Path $LogDir) {
        Get-ChildItem $LogDir -Filter *.log | ForEach-Object {
            "  {0,-12} {1,8:N1} KB  {2}" -f $_.Name, ($_.Length/1KB), $_.LastWriteTime
        }
    }
    Write-Host ""
}

if ($Status) { Show-Status; return }

# 注册"当前用户 + Limited + 登录触发"的任务不需要提权；只有防火墙规则才需要。
# 所以不硬性拦，失败时再提示。
if (-not (Test-Admin)) {
    Write-Host "提示：非管理员会话。计划任务通常仍可注册；若失败请用管理员 PowerShell 重试。" -ForegroundColor Yellow
}

if ($Uninstall) {
    foreach ($n in @($TaskName) + $LegacyTasks) {
        if (Get-ScheduledTask -TaskName $n -ErrorAction SilentlyContinue) {
            Unregister-ScheduledTask -TaskName $n -Confirm:$false
            Write-Host "已删除任务: $n" -ForegroundColor Yellow
        }
    }
    Write-Host "完成。注意：数据 (data/) 和模型 (models/) 未删除。" -ForegroundColor Green
    return
}

# ---------- 注册 ----------

if (-not (Test-Path $PythonW)) { throw "找不到 $PythonW，请先创建 .venv 并安装依赖" }
if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory $LogDir | Out-Null }

# 清掉旧版拆分成两个服务时注册的任务（两份模型会挤爆 2GB 显存）
foreach ($n in $LegacyTasks) {
    if (Get-ScheduledTask -TaskName $n -ErrorAction SilentlyContinue) {
        Stop-ScheduledTask -TaskName $n -ErrorAction SilentlyContinue
        Unregister-ScheduledTask -TaskName $n -Confirm:$false
        Write-Host "已移除旧任务: $n" -ForegroundColor Yellow
    }
}

$User = "$env:USERDOMAIN\$env:USERNAME"

function Register-BgeTask {
    param([string]$Name, [string]$Module, [string]$ExtraArgs)

    # 直接执行 pythonw，不经 cmd —— cmd 对多对引号的处理会把带空格路径的命令拆坏。
    # 日志由 Python 自己写（无控制台时 sys.stderr 是 None，见 src/__init__.py）。
    $action = New-ScheduledTaskAction -Execute $PythonW `
        -Argument "-m $Module $ExtraArgs".Trim() -WorkingDirectory $Root

    $trigger = New-ScheduledTaskTrigger -AtLogOn -User $User
    # 兜底补拉（见文件头）。不给 RepetitionDuration 即无限重复
    $watchdog = New-ScheduledTaskTrigger -Once -At (Get-Date) `
        -RepetitionInterval (New-TimeSpan -Minutes 5)
    $principal = New-ScheduledTaskPrincipal -UserId $User -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet `
        -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -ExecutionTimeLimit ([TimeSpan]::Zero) `
        -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) `
        -Hidden -MultipleInstances IgnoreNew

    if (Get-ScheduledTask -TaskName $Name -ErrorAction SilentlyContinue) {
        Unregister-ScheduledTask -TaskName $Name -Confirm:$false
    }
    Register-ScheduledTask -TaskName $Name -Action $action -Trigger @($trigger, $watchdog) `
        -Principal $principal -Settings $settings `
        -Description "BGE-M3 向量检索服务 ($Module)" | Out-Null
    Write-Host "已注册: $Name" -ForegroundColor Green
}

# 先注册再接管端口：注册失败（比如原任务是管理员会话注册的，普通会话无权覆盖）
# 就在这里抛出，不会先把正在跑的服务杀掉。
Register-BgeTask -Name $TaskName -Module "src.server" -ExtraArgs ""

# 端口被占则新实例启动即退出。手工调试跑起来的同项目实例可以安全接管，
# 其他进程占用则停下来交给人判断，不擅自杀。
foreach ($port in @(11555, 11556)) {
    $conn = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    if (-not $conn) { continue }
    $procId = $conn[0].OwningProcess
    $proc = Get-Process -Id $procId -ErrorAction SilentlyContinue
    $wmi = Get-CimInstance Win32_Process -Filter "ProcessId = $procId" -ErrorAction SilentlyContinue

    # 认命令行而不是认路径：venv 的 python.exe 会把镜像路径报成基础解释器
    # （如 C:\Python310\python.exe），按路径前缀判断必然误判成"别人的进程"。
    $isOurs = ($wmi -and $wmi.CommandLine -match 'src\.(server|mcp_server)') -or
              ($proc -and $proc.Path -and $proc.Path.StartsWith($Root, [StringComparison]::OrdinalIgnoreCase))

    if ($isOurs) {
        Write-Host "端口 $port 被本项目实例占用 (PID $procId)，接管中..." -ForegroundColor Yellow
        Stop-Process -Id $procId -Force
        Start-Sleep -Seconds 2
    } else {
        throw ("端口 $port 被 {0} (PID {1}) 占用，命令行: {2}`n不是本项目的进程，请先处理再重试。" -f `
               $proc.ProcessName, $procId, $wmi.CommandLine)
    }
}

Write-Host "`n立即启动一次以验证..." -ForegroundColor Cyan
Start-ScheduledTask -TaskName $TaskName

$deadline = (Get-Date).AddSeconds(120)
$restOk = $false
while ((Get-Date) -lt $deadline) {
    try { Invoke-RestMethod "http://127.0.0.1:11555/health" -TimeoutSec 3 | Out-Null; $restOk = $true; break }
    catch { Start-Sleep -Seconds 3 }
}

if ($restOk) { Write-Host "服务已就绪 http://127.0.0.1:11555" -ForegroundColor Green }
else { Write-Host "服务未在 120 秒内就绪，看 logs\rest.log" -ForegroundColor Red }

Show-Status

Write-Host "局域网地址（REST 与 MCP 同端口）：" -ForegroundColor Cyan
Get-NetIPAddress -AddressFamily IPv4 |
    Where-Object { $_.IPAddress -notmatch '^(127\.|169\.254\.)' } |
    ForEach-Object { "  REST http://{0}:11555      MCP http://{0}:11555/mcp" -f $_.IPAddress }
