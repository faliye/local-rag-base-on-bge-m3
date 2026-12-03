[English](README.md) | [简体中文](README.zh-CN.md) | **日本語**

# BGE-M3 ベクトル検索サービス（MCP + REST）

> 何か月も前に作ったプロジェクトを、ここで公開します。大きめの開発ナレッジベースをお持ちなら、この超ミニマルな自作ツールを試してみてください。

ローカル GPU で [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) を動かし、**コードとドキュメントのセマンティック検索**を提供します。
1 つのプロセスで MCP と REST の両方をポート `11555` で公開します。VRAM 2GB の GTX 1050 に収まるように作りました。

- **MCP**（エージェント向け）：`http://127.0.0.1:11555/mcp`（streamable-http）または stdio
- **REST**（プログラム向け）：OpenAI 互換の `/v1/embeddings` を含みます
- dense（1024 次元）と sparse 語彙重みのハイブリッド検索。中国語・日本語・英語に対応
- 外部のベクトル DB は不要。SQLite と固定長 fp16 ベクトルファイルだけです

ソースコードのコメント、ログ、ツールの説明文は中国語です。

## クイックスタート

開発環境は Windows 10 + Python 3.10 です。Python のコードは Linux（`.venv/bin/python`）でも動くはずですが、未検証です。

```powershell
python -m venv .venv
# この torch は GTX 1050 などの Pascal 世代 GPU にも対応しています
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\download_model.py              # 約 2.2GB
.\.venv\Scripts\python.exe scripts\download_model.py --reranker   # 任意：リランカー

.\.venv\Scripts\python.exe -m src.server
```

GPU がない場合は `BGE_DEVICE=cpu` を設定してください。

Windows の自動起動（タスクスケジューラ。プロセスが落ちても 5 分以内に再起動）：

```powershell
powershell -ExecutionPolicy Bypass -File install_autostart.ps1
powershell -ExecutionPolicy Bypass -File install_autostart.ps1 -Status
powershell -ExecutionPolicy Bypass -File install_autostart.ps1 -Uninstall
```

## プロジェクトをインデックスする

インデックス用スクリプトは Python 標準ライブラリのみを使うので、どのマシンにもコピーして実行できます。

```bash
python scripts/index_project.py --url http://127.0.0.1:11555 \
  --collection my-project --root /path/to/repo --ext .java .ts .py .sh

# ドキュメントは別の collection に分けるのがおすすめです
python scripts/index_project.py --url http://127.0.0.1:11555 \
  --collection my-project-docs --root /path/to/repo/docs --ext .md
```

同期は冪等です。内容が変わっていないファイルはファイル単位のハッシュでスキップし、分割もトークン計算もしません。変更されたファイルは本文が変わったチャンクだけを再エンコードし、行番号・見出し・メタデータは更新します。削除されたファイルはインデックスからも消します（`--no-prune` で無効化）。git リポジトリ内では `git ls-files` でファイルを選ぶため、`.gitignore` が反映されます。

認証情報を含みそうなファイルはスキップします。ただしパターンベースの安全網であり、**保証ではありません**。インデックスする内容はご自身で確認してください。

## Claude Code から使う

プロジェクトのルートに `.mcp.json` を置きます：

```json
{
  "mcpServers": {
    "bge-m3": { "type": "http", "url": "http://127.0.0.1:11555/mcp" }
  }
}
```

サーバーに API キーを設定している場合は `"headers": { "X-API-Key": "your-key" }` を追加します。本物のキーはコミットしないでください。Claude Code の `headersHelper` を使えば、非公開ファイルから読み込めます。

MCP ツール：`list_collections`、`index_documents`、`search`、`get_document`、`delete_documents`、`embed_texts`、`store_status`。

## LAN からのアクセスとセキュリティ

既定では `127.0.0.1` のみで待ち受けます。LAN に公開する場合：

```powershell
$env:BGE_HOST = "0.0.0.0"
$env:BGE_API_KEY = "十分に長いランダムな文字列"
.\start_server.ps1
```

キーは `BGE_API_KEY`、未設定ならリポジトリ直下の `.api-key`（`.gitignore` 済み）から読み込みます。キーを設定すると、**すべての HTTP エンドポイント**（REST、`/health`、`/docs`、`/mcp`、単独起動の `python -m src.mcp_server --http`）で `X-API-Key` が必須になります。キーなしでループバック以外のアドレスを指定すると、`BGE_ALLOW_NO_AUTH=1` を明示しない限り起動を拒否します。通信は平文の HTTP なので、信頼できるネットワーク内でのみ使い、インターネットには公開しないでください。

タスクスケジューラは `start_server.ps1` を経由しないため、キーは `.api-key` で渡し、`BGE_HOST` はユーザー環境変数に設定してください。なお `install_autostart.ps1` の起動確認はキーなしで `/health` を呼ぶため、キーを設定していると失敗と表示されます。Windows ではポートの許可も必要です（同一サブネットに限定）：

```powershell
New-NetFirewallRule -DisplayName "BGE-M3" -Direction Inbound -Protocol TCP `
  -LocalPort 11555 -Action Allow -RemoteAddress LocalSubnet
```

## 検索結果の指し示し方

`uid = {collection}::{doc_id}#{chunk_index}`

| 項目 | 役割 |
|---|---|
| `collection` | プロジェクトの分離 |
| `doc_id` | 相対パス。安定していて読みやすく、そのまま開けます |
| `metadata` | 絞り込み条件。例：`{"kind":"service","ext":".java"}` |

`collection`、`doc_id_prefix`、`where` の順に絞り込みます。ヒットには位置情報（`パス:開始-終了` と見出しまたはシンボル名）が付くので、エージェントは元ファイルを直接読めます。

## チャンク分割

| 種類 | 方法 | フォールバック |
|---|---|---|
| Java / TS / TSX / JS / shell / Rust | tree-sitter AST | 正規表現 |
| WGSL | トップレベル宣言 | |
| Python | 標準ライブラリ `ast` | tree-sitter、次に正規表現 |
| Markdown | 見出し階層 | |
| SQL / YAML / properties | 構造の境界 | |
| その他 | 段落 | |

得られた教訓：非常に長い 1 行は行内で分割する。見出しをまたいで断片を結合しない。ドキュメントコメントは対象のシンボルと一緒にする。import だけのファイル先頭は捨てる。コードフェンスは分断しない。

## REST API

| メソッド | パス | 内容 |
|---|---|---|
| POST | `/search` | 検索 |
| POST | `/index` | ドキュメントの登録 |
| GET | `/sync/token` | 安全な削除のためのリビジョン番号 |
| POST | `/prune` | 存在しなくなったドキュメントを削除 |
| GET | `/collections` | コレクション一覧 |
| GET | `/collections/{c}/doc_ids` | ドキュメント ID 一覧 |
| GET | `/collections/{c}/documents/{doc_id}` | 全文の取得 |
| DELETE | `/collections/{c}` | `doc_ids` か `doc_id_prefix` で削除。コレクション全体は `all=true` が必要 |
| POST | `/embed`、`/v1/embeddings` | ベクトルのみ取得 |
| GET | `/health`、`/stats`、`/docs` | 状態と Swagger |

## VRAM 2GB で動かすために

- fp32 の重み（2.3GB）は載らないため fp16 が必須です。fp32 とのコサイン類似度の差は 0.001 以内でした。
- **プロセスは 1 つだけ**にします。モデルを 2 つ読み込むと WDDM 環境ではシステムメモリにあふれ、メモリ不足エラーは出ずに数倍遅くなります。
- 推論と書き込みは直列化しているので、同時リクエストは待ち行列に入ります。検索クエリはインデックス処理より優先されます。
- コミットメモリを抑えるため、CPU スレッド数を制限しています（`BGE_CPU_THREADS`）。
- 検索はメモリ上のベクトルに対する総当たりの内積です。10 万件程度までは高速ですが、それ以上は ANN インデックスが必要です。

## 設定

| 環境変数 | 既定値 | 内容 |
|---|---|---|
| `BGE_HOST` / `BGE_PORT` | `127.0.0.1` / `11555` | 待ち受けアドレス |
| `BGE_API_KEY` | 空 | 設定すると `X-API-Key` ヘッダーが必須。未設定なら `.api-key` |
| `BGE_API_KEY_FILE` | `.api-key` | そのファイルの場所 |
| `BGE_CPU_THREADS` | `2` | BLAS と torch の CPU スレッド数。`0` で無制限 |
| `BGE_ALLOW_NO_AUTH` | 空 | `1` でキーなしの外部公開を許可 |
| `BGE_DEVICE` / `BGE_DTYPE` | `auto` / `fp16` | CPU では fp32 にフォールバック |
| `BGE_MAX_LENGTH` | `512` | チャンクの最大トークン数 |
| `BGE_BATCH_SIZE` / `BGE_TOKEN_BUDGET` | `8` / `8192` | VRAM の制御 |
| `BGE_DATA_DIR` | `data/` | ベクトルストアの場所 |
| `BGE_MAX_BODY_MB` / `BGE_MAX_TEXTS` | `32` / `512` | リクエストの上限 |
| `BGE_RERANK_DEVICE` | `cuda` | VRAM が足りなければ `cpu` |

## テスト

```powershell
.\.venv\Scripts\python.exe -m pytest tests --ignore=tests\test_incremental.py

# 以下はキー未設定で起動中のサーバーが必要です。このリポジトリ自体をサンプルにします
.\.venv\Scripts\python.exe scripts\index_project.py --url http://127.0.0.1:11555 --collection bge-m3-demo --root . --ext .py
.\.venv\Scripts\python.exe tests\run_eval.py      # hit@1 / hit@3 / MRR
$env:BGE_LIVE_TESTS = "1"; .\.venv\Scripts\python.exe -m pytest tests\test_response_shape.py
```

[tests/eval_cases.json](tests/eval_cases.json) はご自身のプロジェクト向けの質問に差し替えてください。検索に影響する変更は、スコアを測ってから採用します。

## ライセンス

[MIT](LICENSE)。モデルの重みは同梱していません。Hugging Face 上の各ライセンスに従います。
