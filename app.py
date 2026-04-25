import random
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st

try:
    import faiss
    from sentence_transformers import SentenceTransformer
except Exception:
    faiss = None
    SentenceTransformer = None

st.set_page_config(
    page_title="痛みを察知する暗黙知 学習アプリ",
    page_icon="🩺",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
IMPLICIT_PATH = BASE_DIR / "implicit_knowledge.csv"
CASE_PATH = BASE_DIR / "case_bank.csv"

IMPLICIT_COLUMNS = ["category", "focus", "cue", "interpretation", "action", "example"]
CASE_COLUMNS = [
    "case_title",
    "situation",
    "patient_info",
    "observation_points",
    "teaching_point",
    "missed_point",
]

PAIN_KEYWORDS: Dict[str, List[str]] = {
    "表情": ["顔", "表情", "しかめ", "苦悶", "眉間", "険しい", "こわば"],
    "姿勢・動作": ["体位", "動き", "動作", "身じろぎ", "かばう", "寝返り", "起き上がり", "離床"],
    "声・ことば": ["うめき", "訴え", "痛い", "しんどい", "つらい", "苦しい", "言わない", "大丈夫"],
    "バイタル": ["脈", "心拍", "血圧", "呼吸", "発汗", "spo2", "体温", "頻脈"],
    "生活の変化": ["食欲", "眠れ", "睡眠", "活動", "歩行", "会話", "不眠", "だるい"],
    "関係性・雰囲気": ["いつもと違う", "違和感", "雰囲気", "遠慮", "我慢", "話しにくい", "口数"],
    "病態・治療": ["術後", "創部", "炎症", "浮腫", "褥瘡", "がん", "骨折", "点滴", "ドレーン", "処置"],
    "検査データ": ["crp", "wbc", "検査", "データ", "炎症反応", "白血球"],
}

ANSWER_RUBRIC: Dict[str, List[str]] = {
    "表情": ["表情", "顔", "しかめ", "こわば"],
    "動作": ["動き", "姿勢", "体位", "かばう", "寝返り", "起き上がり", "離床"],
    "バイタル": ["脈", "血圧", "呼吸", "spo2", "バイタル", "発汗"],
    "生活": ["食欲", "睡眠", "生活", "活動", "歩行", "会話"],
    "関係性": ["遠慮", "我慢", "不安", "訴えにくい", "言いにくい", "関係"],
    "看護行動": ["観察", "確認", "聴く", "質問", "声をかける", "記録", "評価"],
}

EXPANSION_DICT: Dict[str, List[str]] = {
    "認知症": ["訴えが少ない", "行動変化", "表情変化", "非言語的サイン", "拒否"],
    "高齢者": ["我慢", "遠慮", "ADL低下", "生活行動の変化", "訴えにくさ"],
    "術後": ["創部痛", "体動時痛", "離床困難", "深呼吸を避ける", "創部をかばう"],
    "がん": ["慢性疼痛", "倦怠感", "不安", "全人的苦痛", "生活への影響"],
    "表情": ["顔をしかめる", "眉間のしわ", "苦悶表情", "表情が硬い"],
    "動かない": ["活動量低下", "体動減少", "ADL低下", "離床困難"],
    "眠れない": ["不眠", "夜間苦痛", "不穏", "睡眠障害"],
    "食べない": ["食欲低下", "摂取量低下", "倦怠感", "悪心"],
    "痛いと言わない": ["我慢", "遠慮", "非言語的サイン", "表情や動作の変化"],
}


def normalize_text(text: str) -> str:
    text = str(text).lower().strip().replace("　", " ")
    text = re.sub(r"[。、・,，．.!！?？\n\r\t]", " ", text)
    return re.sub(r"\s+", " ", text)


def count_keyword_matches(query: str) -> List[str]:
    query_n = normalize_text(query)
    return [label for label, words in PAIN_KEYWORDS.items() if any(w in query_n for w in words)]


def ensure_columns(df: pd.DataFrame, required: List[str], file_name: str) -> pd.DataFrame:
    for col in required:
        if col not in df.columns:
            df[col] = ""
    df = df[required].fillna("")
    if file_name == "implicit_knowledge.csv":
        df = df[df["category"].astype(str) != "カテゴリ"]
    return df.reset_index(drop=True)


@st.cache_data
def load_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    implicit_df = pd.read_csv(IMPLICIT_PATH, encoding="utf-8-sig")
    case_df = pd.read_csv(CASE_PATH, encoding="utf-8-sig")
    implicit_df = ensure_columns(implicit_df, IMPLICIT_COLUMNS, "implicit_knowledge.csv")
    case_df = ensure_columns(case_df, CASE_COLUMNS, "case_bank.csv")
    return implicit_df, case_df


def make_implicit_text(row: pd.Series) -> str:
    return "。".join([
        f"カテゴリ:{row.get('category', '')}",
        f"暗黙知:{row.get('focus', '')}",
        f"観察の手がかり:{row.get('cue', '')}",
        f"解釈:{row.get('interpretation', '')}",
        f"看護行動:{row.get('action', '')}",
        f"具体例:{row.get('example', '')}",
    ])


def make_case_text(row: pd.Series) -> str:
    return "。".join([
        f"事例名:{row.get('case_title', '')}",
        f"状況:{row.get('situation', '')}",
        f"患者情報:{row.get('patient_info', '')}",
        f"観察ポイント:{row.get('observation_points', '')}",
        f"学習ポイント:{row.get('teaching_point', '')}",
        f"見落としやすい視点:{row.get('missed_point', '')}",
    ])


@st.cache_resource(show_spinner=False)
def load_embedding_model():
    if SentenceTransformer is None:
        st.error("sentence-transformers または faiss-cpu が読み込めません。requirements.txt を確認してください。")
        st.stop()
    return SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")


@st.cache_resource(show_spinner=False)
def build_vector_index(texts: Tuple[str, ...]):
    if faiss is None:
        st.error("faiss-cpu が読み込めません。requirements.txt を確認してください。")
        st.stop()
    model = load_embedding_model()
    embeddings = model.encode(list(texts), convert_to_numpy=True, show_progress_bar=False).astype("float32")
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def expand_query(query: str) -> List[str]:
    queries = [query]
    query_n = normalize_text(query)

    for key, words in EXPANSION_DICT.items():
        if key in query_n:
            queries.extend([f"{query} {word}" for word in words])

    matched_labels = count_keyword_matches(query)
    for label in matched_labels:
        queries.append(f"{query} {label} 痛みのサイン 観察 解釈 看護行動")

    if len(queries) == 1:
        queries.append(f"{query} 表情 動作 生活 関係性 病態")

    return list(dict.fromkeys(queries))[:8]


def vector_search(query: str, df: pd.DataFrame, text_func, top_k: int) -> List[dict]:
    model = load_embedding_model()
    texts = tuple(text_func(row) for _, row in df.iterrows())
    index = build_vector_index(texts)
    expanded_queries = expand_query(query)

    all_hits = []
    for expanded in expanded_queries:
        q_vec = model.encode([expanded], convert_to_numpy=True, show_progress_bar=False).astype("float32")
        faiss.normalize_L2(q_vec)
        scores, indices = index.search(q_vec, min(top_k, len(df)))
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            row = df.iloc[int(idx)].to_dict()
            row["score"] = round(float(score), 3)
            row["expanded_query"] = expanded
            all_hits.append(row)

    unique_hits = []
    seen = set()
    for item in sorted(all_hits, key=lambda x: x["score"], reverse=True):
        key = tuple(str(item.get(col, "")) for col in df.columns[:2])
        if key not in seen:
            unique_hits.append(item)
            seen.add(key)
    return unique_hits[:top_k]


def retrieve_implicit_knowledge(query: str, implicit_df: pd.DataFrame, top_k: int = 5) -> List[dict]:
    hits = vector_search(query, implicit_df, make_implicit_text, top_k)
    for item in hits:
        item["reasons"] = [f"ベクトル検索で意味的に関連：{item.get('expanded_query', query)}"]
    return hits


def retrieve_cases(query: str, case_df: pd.DataFrame, top_k: int = 3) -> List[dict]:
    return vector_search(query, case_df, make_case_text, top_k)


def evaluate_answer(answer: str) -> Tuple[int, Dict[str, bool]]:
    answer_n = normalize_text(answer)
    detail: Dict[str, bool] = {}
    score = 0
    for key, words in ANSWER_RUBRIC.items():
        hit = any(w in answer_n for w in words)
        detail[key] = hit
        if hit:
            score += 1
    return score, detail


def generate_reflection_question(query: str) -> str:
    matched_labels = count_keyword_matches(query)
    if "表情" in matched_labels:
        return "表情の変化は、痛みだけでなく不安や我慢の可能性もあります。どの場面で表情が変わるか考えてみましょう。"
    if "姿勢・動作" in matched_labels:
        return "どの動きで苦痛が強まるでしょうか。部位、体位変換、起き上がりとの関係を考えてみましょう。"
    if "生活の変化" in matched_labels:
        return "食事、睡眠、活動量の変化から、痛みが生活にどう影響しているかを言語化してみましょう。"
    return random.choice([
        "患者が『痛い』と言っていなくても、何を根拠に痛みを推測できますか。",
        "身体面だけでなく、生活や関係性の視点からも考えられますか。",
        "次に確認したい観察項目と、その理由を書いてみましょう。",
    ])


def generate_feedback(user_answer: str) -> str:
    good_points = []
    suggestions = []
    score, detail = evaluate_answer(user_answer)
    mapping = {
        "表情": "表情に着目できています。",
        "動作": "姿勢や動作に着目できています。",
        "バイタル": "客観的指標を取り入れています。",
        "生活": "生活への影響に目を向けられています。",
        "関係性": "心理面や関係性の視点が含まれています。",
        "看護行動": "次の看護行動まで考えられています。",
    }
    for key, sentence in mapping.items():
        if detail[key]:
            good_points.append(sentence)
    if score <= 1:
        suggestions.append("まずは表情・姿勢や動作・バイタル・生活への影響の4点から整理してみましょう。")
    if not detail["生活"]:
        suggestions.append("痛みが食事、睡眠、活動量にどう影響しているかも考えてみましょう。")
    if not detail["関係性"]:
        suggestions.append("患者が痛みを言葉にしにくい理由や遠慮の可能性にも目を向けてみましょう。")
    if not detail["看護行動"]:
        suggestions.append("何を追加で観察し、どのように声をかけるかまで書くと、より実践的になります。")
    lines = ["【フィードバック】", f"総合スコア：{score} / 6"]
    if good_points:
        lines.append("よい点：")
        lines.extend([f"・{p}" for p in good_points])
    if suggestions:
        lines.append("次に広げたい視点：")
        lines.extend([f"・{s}" for s in suggestions])
    return "\n".join(lines)


def build_learning_output(query: str, implicit_results: List[dict], case_results: List[dict]) -> str:
    lines = ["### 考えられる学習の視点"]
    if not implicit_results:
        lines.append("関連する知識候補が見つかりませんでした。別の言葉や具体的な患者の様子で入力してみてください。")
        return "\n".join(lines)

    for i, item in enumerate(implicit_results, start=1):
        lines.append(f"**{i}. {item.get('focus', '')}**")
        if item.get("category"):
            lines.append(f"- カテゴリ：{item.get('category', '')}")
        if item.get("cue"):
            lines.append(f"- 観察の手がかり：{item.get('cue', '')}")
        if item.get("interpretation"):
            lines.append(f"- どう解釈できるか：{item.get('interpretation', '')}")
        if item.get("action"):
            lines.append(f"- 次にどう関わるか：{item.get('action', '')}")
        if item.get("example"):
            lines.append(f"- 具体例：{item.get('example', '')}")
        if item.get("score") is not None:
            lines.append(f"- 類似度：{item.get('score')}")
        if item.get("reasons"):
            lines.append(f"- この候補を選んだ理由：{'、'.join(item.get('reasons', []))}")
        lines.append("")

    if case_results:
        lines.append("### 関連する事例")
        for case in case_results:
            lines.append(f"**{case.get('case_title', '')}**")
            if case.get("situation"):
                lines.append(f"- 状況：{case.get('situation', '')}")
            if case.get("patient_info"):
                lines.append(f"- 患者情報：{case.get('patient_info', '')}")
            if case.get("observation_points"):
                lines.append(f"- 観察ポイント：{case.get('observation_points', '')}")
            if case.get("teaching_point"):
                lines.append(f"- 学習ポイント：{case.get('teaching_point', '')}")
            if case.get("missed_point"):
                lines.append(f"- 見落としやすい視点：{case.get('missed_point', '')}")
            if case.get("score") is not None:
                lines.append(f"- 類似度：{case.get('score')}")
            lines.append("")

    lines.append("### 自分で考えてみましょう")
    lines.append(generate_reflection_question(query))
    return "\n".join(lines)


def init_session_state() -> None:
    if "history" not in st.session_state:
        st.session_state.history = []


def record_history(mode: str, query: str, score: int | None = None) -> None:
    st.session_state.history.append({"mode": mode, "query": query, "score": score})


def render_sidebar() -> str:
    st.sidebar.title("学習メニュー")
    mode = st.sidebar.radio("モードを選んでください", ["自由質問モード", "ケース学習モード", "振り返りモード"])
    st.sidebar.markdown("---")
    st.sidebar.markdown("### この教材で学べること")
    st.sidebar.write("・患者が痛みを言葉にしなくても察知する視点")
    st.sidebar.write("・身体・生活・関係性から痛みを考える力")
    st.sidebar.write("・観察から解釈、次の看護行動へつなげる力")
    st.sidebar.markdown("---")
    st.sidebar.caption("検索方式：Query Expansion + ベクトル検索（FAISS）")
    if st.sidebar.button("学習履歴を消去", use_container_width=True):
        st.session_state.history = []
        st.sidebar.success("学習履歴を消去しました。")
    return mode


def render_history() -> None:
    if not st.session_state.history:
        return
    st.markdown("### 学習履歴")
    st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)


def render_query_expansion_preview(query: str) -> None:
    with st.expander("拡張された検索クエリを確認する"):
        for q in expand_query(query):
            st.write(f"・{q}")


def main() -> None:
    init_session_state()
    implicit_df, case_df = load_data()

    st.title("🩺 痛みを察知する暗黙知 学習アプリ")
    st.caption("Query Expansion RAGを参考にした、API不要のベクトル検索型教材プロトタイプ")

    mode = render_sidebar()
    tab1, tab2, tab3 = st.tabs(["学習画面", "教材の使い方", "教材データ"])

    with tab1:
        if mode == "自由質問モード":
            st.subheader("自由質問モード")
            st.write("患者の様子や自分の気づきを入力すると、意味的に近い暗黙知と事例を検索します。")
            query = st.text_area(
                "患者の様子や気づきを入力してください",
                height=120,
                placeholder="例：顔をしかめていて、寝返りのたびに動きが止まる。痛いとは言わないが食欲も落ちている。",
            )
            top_k = st.slider("表示する暗黙知の数", 3, 10, 5)
            if st.button("学習の視点をみる", use_container_width=True, type="primary"):
                if not query.strip():
                    st.warning("入力してください。")
                else:
                    with st.spinner("質問を拡張し、ベクトル検索しています。初回は少し時間がかかります。"):
                        implicit_results = retrieve_implicit_knowledge(query, implicit_df, top_k=top_k)
                        case_results = retrieve_cases(query, case_df, top_k=2)
                    render_query_expansion_preview(query)
                    st.markdown(build_learning_output(query, implicit_results, case_results))
                    record_history("自由質問", query)

        elif mode == "ケース学習モード":
            st.subheader("ケース学習モード")
            case_titles = case_df["case_title"].tolist()
            selected_case = st.selectbox("事例を選んでください", case_titles)
            selected_row = case_df[case_df["case_title"] == selected_case].iloc[0]
            st.markdown("### 事例")
            st.write(selected_row.get("situation", ""))
            st.write(selected_row.get("patient_info", ""))
            learner_input = st.text_area(
                "この事例で、痛みを疑う根拠・観察したいこと・どう関わるかを書いてください",
                height=180,
                placeholder="例：表情や動作の変化から痛みを疑う。まず体動時の表情、創部の状態、バイタル、睡眠状況を確認したい。",
            )
            col1, col2 = st.columns(2)
            with col1:
                if st.button("学習支援を表示", use_container_width=True):
                    query_seed = " ".join([
                        str(selected_row.get("situation", "")),
                        str(selected_row.get("patient_info", "")),
                        learner_input,
                    ])
                    with st.spinner("関連する暗黙知をベクトル検索しています。"):
                        implicit_results = retrieve_implicit_knowledge(query_seed, implicit_df, top_k=5)
                        case_results = retrieve_cases(query_seed, case_df, top_k=2)
                    render_query_expansion_preview(query_seed)
                    st.markdown(build_learning_output(query_seed, implicit_results, case_results))
                    record_history("ケース学習", selected_case)
            with col2:
                if st.button("振り返りフィードバック", use_container_width=True):
                    if not learner_input.strip():
                        st.warning("まず自分の考えを書いてください。")
                    else:
                        score, _ = evaluate_answer(learner_input)
                        st.text(generate_feedback(learner_input))
                        record_history("ケース振り返り", selected_case, score)

        else:
            st.subheader("振り返りモード")
            reflection = st.text_area(
                "自分の考えを書いてください",
                height=220,
                placeholder="例：患者は痛みをはっきり言葉にしていないが、表情のこわばりや体動の少なさ、食欲低下から痛みを抱えている可能性がある。",
            )
            if st.button("振り返りを確認する", use_container_width=True):
                if not reflection.strip():
                    st.warning("入力してください。")
                else:
                    score, detail = evaluate_answer(reflection)
                    st.text(generate_feedback(reflection))
                    checked = [k for k, v in detail.items() if v]
                    if checked:
                        st.write("確認できた観点：", "、".join(checked))
                    with st.spinner("あわせて確認したい視点をベクトル検索しています。"):
                        implicit_results = retrieve_implicit_knowledge(reflection, implicit_df, top_k=4)
                    if implicit_results:
                        st.markdown("### あわせて確認したい視点")
                        for item in implicit_results:
                            st.write(f"・{item.get('focus', '')}（{item.get('category', '')}／類似度 {item.get('score')}）")
                    record_history("振り返り", reflection[:30], score)
        render_history()

    with tab2:
        st.subheader("教材の使い方")
        st.write("この教材は、患者が痛みを言葉にしていない場面でも、何を手がかりに痛みを考えるかを学ぶためのものです。")
        st.write("学生の入力を複数の検索クエリに広げ、CSV教材の内容と意味的に近い暗黙知・事例をベクトル検索します。")
        st.write("生成AI APIは使いません。教材CSV、sentence-transformers、FAISSを用いたローカル検索型の教材です。")
        st.markdown("### CSVの項目")
        st.code(
            "implicit_knowledge.csv:\ncategory,focus,cue,interpretation,action,example\n\n"
            "case_bank.csv:\ncase_title,situation,patient_info,observation_points,teaching_point,missed_point",
            language="text",
        )
        st.markdown("### 参考にした設計")
        st.write("Query Expansion RAGの考え方を、AWSではなくStreamlit単体で動く教材アプリ向けに簡略化しています。")

    with tab3:
        st.subheader("教材データ")
        st.markdown("#### 暗黙知データ")
        st.dataframe(implicit_df, use_container_width=True, hide_index=True)
        st.markdown("#### 事例データ")
        st.dataframe(case_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
