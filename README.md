# 痛みを察知する暗黙知 学習アプリ（Query Expansion + ベクトル検索版）

このアプリは、患者が痛みを言葉にしていない場面でも、何を手がかりに痛みを推測するかを学ぶための Streamlit 教材です。

GitHub の `query-expansion-rag` の考え方を参考に、以下の流れで動くように再構成しています。

1. 学生の質問・記述を受け取る
2. 質問に関連する語を追加して検索クエリを広げる
3. CSV教材をベクトル化する
4. FAISSで意味的に近い暗黙知・事例を検索する
5. 学習用の視点として表示する

OpenAI や Anthropic などの生成AI APIは使いません。

## 含まれるファイル

- `app.py` : アプリ本体
- `implicit_knowledge.csv` : 暗黙知データ
- `case_bank.csv` : 事例データ
- `requirements.txt` : 必要ライブラリ
- `.streamlit/config.toml` : Streamlit表示設定
- `.gitignore` : Git管理除外設定
- `README.md` : この説明ファイル

## 起動方法

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Cloudに公開する場合

GitHubにこのフォルダ内のファイルをアップロードし、Streamlit Cloudで `app.py` を指定してDeployしてください。

初回起動時は、sentence-transformersのモデルを読み込むため少し時間がかかります。

## CSVの列

### implicit_knowledge.csv

```text
category,focus,cue,interpretation,action,example
```

### case_bank.csv

```text
case_title,situation,patient_info,observation_points,teaching_point,missed_point
```

## 注意

この版では `secrets.toml` は不要です。APIキー設定も不要です。
