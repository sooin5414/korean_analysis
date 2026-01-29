import warnings, re, json, time, random, pickle, joblib
import os

warnings.filterwarnings("ignore", message="Using a non-tuple sequence")
warnings.filterwarnings("ignore", message="apply_permutation is deprecated")

import pandas as pd
import numpy as np
from dotenv import load_dotenv
import torch, torch.serialization as ts
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Callable
import streamlit as st
from contextlib import contextmanager
from functools import lru_cache
from collections import defaultdict
from huggingface_hub import hf_hub_download
from supar import Parser
from kiwipiepy import Kiwi
from spacy import displacy

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    BertForTokenClassification,
)
import openai
from openai import OpenAI
from httpx import ReadTimeout

################################
# 0) Torch 2.6 safe-load patch
import torch

torch.cuda.set_device(0)
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


@contextmanager
def allow_pickle_load():
    # PyTorch 2.6의 기본 safe-load 제약 완화 (supar pickle 호환)
    orig_load, orig_ts_load = torch.load, ts.load

    def patched_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return orig_load(*args, **kwargs)

    def patched_ts_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return orig_ts_load(*args, **kwargs)

    torch.load, ts.load = patched_load, patched_ts_load
    try:
        yield
    finally:
        torch.load, ts.load = orig_load, orig_ts_load


# ========================= 1) App Config =========================
st.set_page_config(page_title="Korean Inline Gloss + Syntax", layout="wide")
st.title("✨구문분석 + Glossing:sparkles:")


# OPENAI_MODEL_NAME = os.getenv("OPENAI_MODEL_NAME", "gpt-4o")
# OPENAI_TEMPERATURE = float(os.getenv("OPENAI_TEMPERATURE", "0.0"))
# OPENAI_MAX_OUTPUT_TOKENS = int(os.getenv("OPENAI_MAX_OUTPUT_TOKENS", "16"))


# ========================= 3) Seeds/Device =========================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(42)

device_pos = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
device_ce = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
print("현재 사용 중인 디바이스:", device_pos)
print("PyTorch가 인식한 현재 디바이스 인덱스:", torch.cuda.current_device())
print("디바이스 이름:", torch.cuda.get_device_name(torch.cuda.current_device()))
# ========================= 2) Sidebar =========================
st.sidebar.header("⚙️ 모델/옵션")


# Gloss dict (pickle) 경로
GLOSS_PKL_PATH = st.sidebar.text_input("gloss_dict.pkl 경로", "gloss_dict.pkl")

# POS/CE 경로
MODEL_PATH_POS = st.sidebar.text_input("POS 태거 경로", "model_3_to_1")
TOKENIZER_PATH_POS = st.sidebar.text_input("POS 토크나이저 경로", "model_3_to_1")
LABEL_ENCODER_PATH = st.sidebar.text_input("LabelEncoder(pkl) 경로", "le_joint.pkl")

MODEL_PATH_CE = st.sidebar.text_input("CE 모델 경로", "./klue_roberta_ce_listwise_llrd")
TOKENIZER_PATH_CE = st.sidebar.text_input(
    "CE 토크나이저 경로", "./klue_roberta_ce_listwise_llrd"
)

TAU = 1.0
MARGIN = st.sidebar.slider("CE 마진 (top1-top2 최소)", 0.0, 1.0, 0.00, 0.01)


USE_LLM = True


################################
# 1) Model loader (Jupyter cache)
################################
@st.cache_resource(show_spinner=True)
def load_resources(repo="KoichiYasuoka/roberta-large-korean-morph-upos"):
    supar_path = hf_hub_download(repo_id=repo, filename="supar.model")
    with allow_pickle_load():
        parser = Parser.load(supar_path, device="cuda:0")
        parser.model.to("cuda:0")
        print("SuPar device:", next(parser.model.parameters()).device)

    kiwi = Kiwi()
    return parser, kiwi


def load_pos_model(path_model, path_tok, label_encoder_path):
    tok = AutoTokenizer.from_pretrained(path_tok, use_fast=True)
    mdl = BertForTokenClassification.from_pretrained(path_model)
    le = joblib.load(label_encoder_path)
    return tok, mdl, le


def load_ce_model(path_model, path_tok):
    tok = AutoTokenizer.from_pretrained(path_tok)
    mdl = AutoModelForSequenceClassification.from_pretrained(path_model)
    return tok, mdl


@st.cache_resource(show_spinner=True)
def load_openai_client():
    return OpenAI(api_key=OPENAI_API_KEY)


@st.cache_resource(show_spinner=True)
def load_gloss_pickle(pkl_path: str):
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


# ========================= 5) Data/Dicts =========================
try:
    gloss_dict = load_gloss_pickle(GLOSS_PKL_PATH)
    st.success(f"사전 로드 완료: {len(gloss_dict):,} entries")
except Exception as e:
    gloss_dict = {}
    st.warning(f"사전 로드 실패: {e} (룰/LLM만 사용)")

POS_MAP = {
    "NNG": "명사",
    "NNP": "명사",
    "NNB": "의존 명사",
    "NP": "대명사",
    "NR": "수사",
    "VV": "동사",
    "VX": "보조 동사",
    "VA": "형용사",
    "VCN": "형용사",
    "VCP": "형용사",
    "MAG": "부사",
    "MAJ": "부사",
    "MM": "관형사",
    "MMA": "관형사",
    "MMD": "관형사",
    "MMN": "관형사",
    "IC": "감탄사",
    "JKS": "조사",
    "JKC": "조사",
    "JKG": "조사",
    "JKO": "조사",
    "JKB": "조사",
    "JKV": "조사",
    "JKQ": "조사",
    "JX": "조사",
    "JC": "조사",
    "EP": "어미",
    "EF": "어미",
    "EC": "어미",
    "ETN": "어미",
    "ETM": "어미",
    "XPN": "접사",
    "XSN": "접사",
    "XSV": "접사",
    "XSA": "접사",
    "XR": "명사",
    "SF": "품사 없음",
    "SH": "한자",
    "SL": "외국어",
    "SN": "숫자",
    "SO": "품사 없음",
    "SP": "품사 없음",
    "SS": "품사 없음",
    "SW": "기호",
    "NA": "품사 없음",
}
POS_ENG_MAP = {
    "NNG": "General Noun",
    "NNP": "Proper Noun",
    "NNB": "Bound Noun",
    "NR": "Numeral",
    "NP": "Pronoun",
    "VV": "Verb",
    "VA": "Adjective",
    "VX": "Auxiliary Verb",
    "VCP": "Copula",
    "VCN": "Negative Copula",
    "MM": "Determiner",
    "MMA": "Determiner",
    "MMD": "Determiner",
    "MMN": "Determiner",
    "MAG": "General Adverb",
    "MAJ": "Conjunctive Adverb",
    "IC": "Interjection",
    "JKS": "Subject Particle",
    "JKC": "Complement Particle",
    "JKG": "Genitive Particle",
    "JKO": "Object Particle",
    "JKB": "Adverbial Particle",
    "JKV": "Vocative Particle",
    "JKQ": "Quotation Particle",
    "JX": "Auxiliary Particle",
    "JC": "Conjunctive Particle",
    "EP": "Pre-final Ending",
    "EF": "Final Ending",
    "EC": "Connecting Ending",
    "ETN": "Nominalizing Ending",
    "ETM": "Modifier Ending",
    "XPN": "Prefix",
    "XSN": "Noun Suffix",
    "XSV": "Verb Suffix",
    "XSA": "Adjective Suffix",
    "XR": "Root",
    "SF": "Punctuation",
    "SE": "Ellipsis",
    "SSO": "Open Parenthesis",
    "SSC": "Close Parenthesis",
    "SC": "Comma",
    "SY": "Symbol",
    "SH": "ChineseChar",
    "SL": "Foreign",
    "SO": "Other Symbol",
    "SP": "Other Symbol",
    "SS": "Other Symbol",
    "SW": "Symbol",
    "SN": "Number",
    "NA": "Other Symbol",
}

# 최소 동작을 위한 간단 룰 (원문 룰셋이 크므로 축약본)
RULE_FORM_POS = {
    "NNG": "명사",
    "NNP": "명사",
    "NNB": "의존 명사",
    "NP": "대명사",
    "NR": "수사",
    "VV": "동사",
    "VX": "보조 동사",
    "VA": "형용사",
    "VCN": "형용사",
    "VCP": "형용사",
    "MAG": "부사",
    "MAJ": "부사",
    "MM": "관형사",
    "MMA": "관형사",
    "MMD": "관형사",
    "MMN": "관형사",
    "IC": "감탄사",
    "JKS": "조사",
    "JKC": "조사",
    "JKG": "조사",
    "JKO": "조사",
    "JKB": "조사",
    "JKV": "조사",
    "JKQ": "조사",
    "JX": "조사",
    "JC": "조사",
    "EP": "어미",
    "EF": "어미",
    "EC": "어미",
    "ETN": "어미",
    "ETM": "어미",
    "XPN": "접사",
    "XSN": "접사",
    "XSV": "접사",
    "XSA": "접사",
    "XR": "명사",
    "SF": "품사 없음",
    "SH": "한자",
    "SL": "외국어",
    "SN": "숫자",
    "SO": "품사 없음",
    "SP": "품사 없음",
    "SS": "품사 없음",
    "SW": "기호",
    "NA": "품사 없음",
}
POS_ENG_MAP = {
    "NNG": "General Noun",
    "NNP": "Proper Noun",
    "NNB": "Bound Noun",
    "NR": "Numeral",
    "NP": "Pronoun",
    "VV": "Verb",
    "VA": "Adjective",
    "VX": "Auxiliary Verb",
    "VCP": "Copula",
    "VCN": "Negative Copula",
    "MM": "Determiner",
    "MMA": "Determiner",
    "MMD": "Determiner",
    "MMN": "Determiner",
    "MAG": "General Adverb",
    "MAJ": "Conjunctive Adverb",
    "IC": "Interjection",
    "JKS": "Subject Particle",
    "JKC": "Complement Particle",
    "JKG": "Genitive Particle",
    "JKO": "Object Particle",
    "JKB": "Adverbial Particle",
    "JKV": "Vocative Particle",
    "JKQ": "Quotation Particle",
    "JX": "Auxiliary Particle",
    "JC": "Conjunctive Particle",
    "EP": "Pre-final Ending",
    "EF": "Final Ending",
    "EC": "Connecting Ending",
    "ETN": "Nominalizing Ending",
    "ETM": "Modifier Ending",
    "XPN": "Prefix",
    "XSN": "Noun Suffix",
    "XSV": "Verb Suffix",
    "XSA": "Adjective Suffix",
    "XR": "Root",
    "SF": "Punctuation",
    "SE": "Ellipsis",
    "SSO": "Open Parenthesis",
    "SSC": "Close Parenthesis",
    "SC": "Comma",
    "SY": "Symbol",
    "SH": "ChineseChar",
    "SL": "Foreign",
    "SO": "Other Symbol",
    "SP": "Other Symbol",
    "SS": "Other Symbol",
    "SW": "Symbol",
    "SN": "Number",
    "NA": "Other Symbol",
}

# ---- Rule dictionaries (trimmed to the essentials you provided) ----
RULE_FORM_POS: Dict[Tuple[str, str], List[str] or str] = {
    ("이", "JKS"): "Subject Marker",
    ("가", "JKS"): "Subject Marker",
    # 주격
    ("을", "JKO"): "Object Marker",
    ("를", "JKO"): "Object Marker",
    ("ᆯ", "JKO"): "Object Marker",  # 목적격
    ("의", "JKG"): "'s/of",  # 관형격(소유)
    ("아", "JKV"): ["VOC"],
    ("야", "JKV"): "Vocative(hey)",  # 호격
    ("라고", "JKQ"): ["QUOT"],
    ("라며", "JKQ"): ["QUOT"],
    ("라니", "JKQ"): ["QUOT"],  # 인용격(대표)
    # --- 부사격조사 (Adverbial, JKB) ---
    # ("에", "JKB"): ["LOC"],                                       # 위치/시점
    ("에서", "JKB"): "at/in/from",
    ("서", "JKB"): "at/in/from",  # 장소-기점/출발점
    ("에게", "JKB"): "to",
    ("한테", "JKB"): "to",
    ("께", "JKB"): "Honorific",  # 여격
    # ("으로", "JKB"): "Towards / by means of / made of / because of / as", ("로", "JKB"): "Towards / by means of / made of / because of / as",     # 도구/방향/자격
    ("와", "JKB"): ["COM"],
    ("과", "JKB"): ["COM"],  # 공귀(함께) 용법
    ("처럼", "JKB"): "lIKE",
    ("같이", "JKB"): "lIKE",
    ("대로", "JKB"): "as/seperately",
    ("만큼", "JKB"): "as much as",
    ("에서부터", "JKB"): "Time/Place ~ from",
    ("서부터", "JKB"): "Time/Place ~ from",
    ("보고", "JKB"): "to",
    ("보다", "JKB"): "than",
    ("에다", "JKB"): "Time/Place particle ~ in/on/in addition to",
    ("치고", "JKB"): "as for",
    ("하고", "JKB"): "with",
    # --- 보조사 (Aux Particles, JX) ---
    ("은", "JX"): "Topic Marker",
    ("는", "JX"): "Topic Marker",  # 주제
    ("도", "JX"): "also/not Even",  # 추가
    ("만", "JX"): "only/just",
    ("뿐", "JX"): "only",
    ("까지", "JX"): "until/to/by/even",
    ("부터", "JX"): "since/from",
    ("마다", "JX"): "every/each",
    ("조차", "JX"): "even",
    ("다가", "JX"): "Time/place particle ~ in/on/in addition to",
    ("대로", "JX"): "as/seperately",
    ("따라", "JX"): "unusually",
    ("만큼", "JX"): "as much as",
    ("밖에", "JX"): "only",
    ("야", "JX"): "Vocative(hey)",
    ("야말로", "JX"): "Topic emphatic",
    ("이야말로", "JX"): "Topic emphatic",
    ("치고", "JX"): "as for",
    # --- 접속조사/접속 계열 (JC) ---
    ("와", "JC"): "and",
    ("과", "JC"): "and",
    ("랑", "JC"): "and",
    ("및", "JC"): ["and"],
    ("나", "JC"): "or",
    ("이나", "JC"): "or",
    ("거나", "JC"): "or",
    ("든지", "JC"): "or",
    ("라든가", "JC"): ["or"],
    ("라든지", "JC"): ["or"],
    ("치고", "JC"): "as for",
    ("하고", "JC"): "and",
    # --- JX로도 나오는 'or' 계열 (분석기마다 JX/JC 혼용 대비) ---
    ("나", "JX"): ["or"],
    ("이나", "JX"): ["or"],
    ("라든가", "JX"): ["or_like"],
    ("라든지", "JX"): ["or_like"],
    # --- 종결어미 (EF) : 대표 표면형들 ---
    ("다", "EF"): "Plain-style Statement",
    ("요", "EF"): "Polite Informal",
    ("까", "EF"): ["INT"],
    ("니", "EF"): "Plain-style Question",
    ("냐", "EF"): "Plain-style Question",
    ("느냐", "EF"): "Plain-style Question",
    ("네", "EF"): ["EXCL"],
    ("군", "EF"): "Exclamation",
    ("라", "EF"): ["IMP"],
    ("자", "EF"): "Let's",
    ("마라", "EF"): ["PROH"],
    ("세요", "EF"): ["IMP.POL"],
    ("습니다", "EF"): "Formal Statment",
    ("습니까", "EF"): "Formal Question",
    ("ᆸ니까", "EF"): "Formal Question",
    ("군요", "EF"): "Exclamation",
    ("지요", "EF"): ["TAG.POL"],
    ("죠", "EF"): ["TAG.POL"],
    ("래", "EF"): "Quoted Statement",
    ("라니", "EF"): "asking back / showing surprise",
    ("리라", "EF"): "shall/will",
    ("으리라", "EF"): "shall/will",
    ("ᆸ시오", "EF"): "Formal Command",
    ("거든", "EF"): "because/actually",
    ("거라", "EF"): "Plain-style Commands",
    ("구나", "EF"): "Exclamation",
    ("로구나", "EF"): "Exclamation",  # exclamation 감탄사
    ("구먼", "EF"): "Exclamation / rebuke",
    ("는구먼", "EF"): "Exclamation / rebuke",
    ("ᆫ가", "EF"): "Familiar-style Question/Exclamation",
    ("는가", "EF"): "Familiar-style Question/Exclamation",
    ("은가", "EF"): "Familiar-style Question/Exclamation",
    ("ᆫ다고", "EF"): "Predicate-ending",
    ("는다고", "EF"): "Predicate-ending",
    ("ᆫ다더라", "EF"): "Hearsay-report",
    ("는다더라", "EF"): "Hearsay-report",
    ("ᆫ다던데", "EF"): "Hearsay Remark",
    ("는다던데", "EF"): "Hearsay Remark",
    ("ᆫ다면서", "EF"): "Hearsay Question",
    ("는다면서", "EF"): "Hearsay Question",
    ("ᆫ다지", "EF"): "Quoted Quesiton",
    ("는다지", "EF"): "Quoted Quesiton",
    ("ᆫ답니다", "EF"): "Quoted Statement(polite)",
    ("는답니다", "EF"): "Quoted Statement(polite)",
    ("답니다", "EF"): "Quoted Statement(polite)",
    ("나", "EF"): "Soft Quesiton",
    ("나요", "EF"): "Soft Quesiton",
    ("냬", "EF"): "Quoted Question",
    ("너라", "EF"): "Plain-style Commands",
    ("네", "EF"): "Simple Statement / Exclamation",
    ("네요", "EF"): "Polite-style Exclamation",
    ("는다니", "EF"): "asking back / showing surprise",
    ("는대", "EF"): "Quoted Statement",
    ("는데", "EF"): "Exclamation / Question",
    ("다니", "EF"): "aksing back / surprise",
    ("다오", "EF"): "please / give me / Soft Statement",
    ("단다", "EF"): "Soft Statement",
    ("대", "EF"): "quoted Statement",
    ("더군", "EF"): "learned from an experience",
    ("더냐", "EF"): "asking about listener's personal experience",
    ("더니", "EF"): "I saw...(and now)",
    ("더라", "EF"): "found that",
    ("더라고", "EF"): "I recall that",
    ("던가", "EF"): "asking / assuming about the past fact",
    ("던데", "EF"): "recollection",
    ("ᆯ게", "EF"): "promise ~ like futures",
    ("을게", "EF"): "promise ~ like futures",
    ("ᆯ걸", "EF"): "I guess / I should have",
    ("을걸", "EF"): "I guess / I should have",
    ("ᆯ까", "EF"): "I wonder if / Shall we~?",
    ("을까", "EF"): "I wonder if / Shall we~?",
    ("ᆯ라", "EF"): "I'm afraid~",
    ("을라", "EF"): "I'm afraid~",
    ("ᆯ래", "EF"): "will(want to)",
    ("을래", "EF"): "will(want to)",
    ("라고", "EF"): "Emphatic statement / asking back",
    ("라니까", "EF"): "Emphatic statement",
    ("란다", "EF"): "Formal, highly addressee-lowering statement",
    ("이란다", "EF"): "Formal, highly addressee-lowering statement",
    ("려나", "EF"): "I guess~",
    ("렵니까", "EF"): "Would you~?",
    ("렵니다", "EF"): "I would like to~",
    ("마", "EF"): "I'll~",
    ("세", "EF"): "Familiar ~ style proposal",
    ("아", "EF"): ("Casual Ending"),
    ("어", "EF"): ("Casual Ending"),
    ("요", "EF"): ("Casual Ending"),
    ("아요", "EF"): ("Polite Casual Ending"),
    ("어요", "EF"): ("Polite Casual Ending"),
    ("여요", "EF"): ("Polite Casual Ending"),
    ("어라", "EF"): "Exclamation",
    ("아라", "EF"): "Exclamation",
    ("아라", "EF"): ("Plain-style Command"),
    ("어라", "EF"): ("Plain-style Command"),
    ("으라", "EF"): ("Plain-style Command"),
    ("어야지", "EF"): ("Determination; reasonableness"),
    ("아야지", "EF"): ("Determination; reasonableness"),
    ("오", "EF"): "Semiformal Statement",
    ("소", "EF"): "Semiformal Statement",
    ("으라면서", "EF"): "You said that~",
    ("라면서", "EF"): "You said that~",
    ("는걸", "EF"): "I guess / Actually",
    ("ᆫ걸", "EF"): "I guess / Actually",
    ("ᆸ시다", "EF"): "Let's, Shall We~",
    ("읍시다", "EF"): "Let's, Shall We~",
    ("자니까", "EF"): "Let's",
    ("잖아", "EF"): "Checking or Correcting",
    ("잖아요", "EF"): "Checking or Correcting",
    (
        "지",
        "EF",
    ): "Asking for agreement or confirmation / making a suggestion / soft question",
    (
        "지요",
        "EF",
    ): "Asking for agreement or confirmation / making a suggestion / soft question",
    ("다니까", "EF"): "Question Ending",
    # --- 연결어미 (EC) : 흔한 표면형 ---
    ("고", "EC"): "and",
    ("서", "EC"): ["and_then"],
    ("지만", "EC"): "but",
    ("는데", "EC"): "but/and",
    ("면", "EC"): "if",
    ("으면", "EC"): "if",
    ("으니", "EC"): "because/when",
    ("으며", "EC"): "and/while doing",
    ("면서", "EC"): "while",
    ("으면서", "EC"): "while",
    ("도록", "EC"): "so that/ to the extent that",
    ("게", "EC"): "so that",
    ("자마자", "EC"): "as soon as",
    ("거나", "EC"): "or/no matter whether or",
    ("든지", "EC"): "either or / whether or not / no matter",
    ("든", "EC"): "either or / whether or not / no matter",
    ("더니", "EC"): "observed",
    ("다가", "EC"): "while doing",
    ("다", "EC"): "while doing",
    ("느라", "EC"): ["because_doing"],
    ("라서", "EC"): "because",
    ("아서", "EC"): "because/and/to",
    ("어서", "EC"): "because/and/to",
    ("ᆯ망정", "EC"): "even if",
    ("을망정", "EC"): "even if",
    ("ᆯ지", "EC"): "whether or not",
    ("을지", "EC"): "whether or not",
    ("ᆯ지언정", "EC"): "even if",
    ("을지언정", "EC"): "even if",
    ("으러", "EC"): "in order to",
    ("러", "EC"): "in order to",
    ("으려고", "EC"): "intention/doubt",
    ("려고", "EC"): "intention/doubt",
    ("으려다가", "EC"): "intended to ~ but",
    ("려다가", "EC"): "intended to ~ but",
    ("려도", "EC"): "even if I try to",
    ("으려도", "EC"): "even if I try to",
    ("으려면", "EC"): "if want to / until",
    ("려면", "EC"): "if want to / until",
    ("으리라고", "EC"): "will/guess",
    ("리라고", "EC"): "will/guess",
    ("므로", "EC"): "because",
    ("으므로", "EC"): "because",
    ("거니와", "EC"): "as well as",
    ("거든", "EC"): "if/even",
    ("건대", "EC"): "as I see/heard/wish/promise",
    ("고서", "EC"): "after doing / if not",
    ("고자", "EC"): "in order to",
    ("기로서니", "EC"): "even if",
    ("기에", "EC"): "because",
    ("길래", "EC"): "because",
    ("는다거나", "EC"): "for example ~ or ~",
    ("ᆫ다거나", "EC"): "for example ~ or ~",
    ("는다고", "EC"): "as / as it is said",
    ("ᆫ다기에", "EC"): "I heard that ... so ...",
    ("는다기에", "EC"): "I heard that ... so ...",
    ("느니", "EC"): "(rather) than",
    ("느라고", "EC"): "because",
    ("ᆫ다면", "EC"): "if(low possibility)",
    ("는다면", "EC"): "if(low possibility)",
    ("다면", "EC"): "if(low possibility)",
    ("다시피", "EC"): "as / almost",
    ("더라도", "EC"): "even if",
    ("던지", "EC"): "so... that...",
    ("되", "EC"): "even though/someone says",
    ("든가", "EC"): "or / no matter",
    ("듯이", "EC"): "as if",
    ("듯", "EC"): "as if",
    ("라", "EC"): "because/but",
    ("라더니", "EC"): "I heared that ... so ...",
    ("랴", "EC"): "and(doing several things at the same time)",
    ("로되", "EC"): "even though",
    ("지마는", "EC"): "but",
    ("자니까", "EC"): "as one suggests",
    ("다고", "EC"): "as / as it is said",
    # --- 선어말어미 (EP) ---
    ("았", "EP"): "Past Tense",
    ("었", "EP"): "Past Tense",
    ("였", "EP"): "Past Tense",
    ("겠", "EP"): "Probably would/will",
    ("시", "EP"): "Honorific",
    ("더", "EP"): ["RET"],
    # --- 관형사형 어미 (ETM) ---
    ("ㄴ", "ETM"): ["ADN.PST"],
    ("은", "ETM"): ["ADN.PST"],
    ("는", "ETM"): ["ADN.PRS"],
    ("ㄹ", "ETM"): ["ADN.FUT"],
    ("을", "ETM"): ["ADN.FUT"],
    ("던", "ETM"): ["ADN.RET"],
    ("으리라는", "ETM"): "that one will/would",
    ("리라는", "ETM"): "that one will/would",
    ("ᆯ", "ETM"): " Adnomial(irrealis/future)",
    ("ᆫ", "ETM"): " Adnomial(attributive)",  # 관형사형
    # --- 명사형 어미 (ETN) ---
    ("기", "ETN"): ["NMLZ"],
    ("ㅁ", "ETN"): ["NMLZ"],
    ("음", "ETN"): ["NMLZ"],
    # --- 보정: 구두점 등 ---
    (".", "SF"): ["."],
    (",", "SP"): [","],
    ("?", "SF"): ["?"],
    ("!", "SF"): ["!"],
    # 보조동사
    ("하", "VX"): "do",
    # VCP 서술격 조사
    ("이", "VCP"): "Copula",
    # 서술적(predicative) 보어 표지: 주어 목적어와 같은 성분을 보충 설명하거나 서술어의 상태,자격, 정체성을 나타내는 보어를 연결하는 조사
    ("이", "JKC"): "Complement Marker",
}
RULE_REGEX_POS = {
    "EF": [
        (re.compile(r".*습니다$"), "Formal Question"),
        (re.compile(r".*습니다$"), "Formal Statement"),
        (re.compile(r".*세요$"), "Polite Command"),
        (re.compile(r".*군요$"), "Exclamation"),
        (re.compile(r".*(지요|죠)$"), "TAG.POL"),
        (re.compile(r".*까$"), "INT"),
        (re.compile(r".*마라$"), "PROH"),
        (re.compile(r".*다$"), "Plain-style Statment"),
        (re.compile(r".*요$"), "Polite Informal"),
        (re.compile(r".*으(니|냐)$"), "Plain-style Question"),
        (re.compile(r".*(네|군)$"), "EXCL"),
        (re.compile(r".*래$"), "Quoted Statement"),
    ],
    "EC": [
        (re.compile(r".*는데도?$"), "even_though"),
        (re.compile(r".*는데$"), "but/and"),
        (re.compile(r".*(으)?니까$"), "because/doing something and realized"),
        (re.compile(r".*서$"), "and then"),
        (re.compile(r".*며$"), "and/while doing"),
        (re.compile(r".*도록$"), "so_that"),
        (re.compile(r".*(거나|든지)$"), "or"),
        (re.compile(r".*자마자$"), "as_soon_as"),
        (re.compile(r".*느라$"), "because_doing"),
        (re.compile(r".*더니$"), "but_then"),
        (re.compile(r"(려야|ㄹ래야|을래야)$"), "want to ~ but"),
        (re.compile(r".*(ᆫ지다면서|는다면서)$"), "saying that"),
        (re.compile(r".*(ᆫ바|는바)$"), "because"),
        (re.compile(r".*(ᆫ지|는지)$"), "vague doubt/judgement"),
        (re.compile(r".*(아|어|여)$"), "and/because"),
        (re.compile(r".*(아|어|여)야지$"), "only if"),
        (re.compile(r".*(아|어|여)야$"), "only if"),
        (re.compile(r".*(아|어|여)도$"), "even though"),
        (re.compile(r".*(아|어|여)다(가)?$"), "and"),
        (re.compile(r".*(으)?나$"), "however/or"),
        (re.compile(r"^자$"), "as / no matter / and"),
    ],
    "EP": [
        (re.compile(r".*(았|었|였)$"), "Past Tense"),
        (re.compile(r".*겠$"), "Would/Will"),
        (re.compile(r".*시$"), "Honorific"),
        (re.compile(r".*더$"), "RET"),
    ],
    "ETM": [
        (re.compile(r".*(ㄴ|은)$"), "ADN.PST"),
        (re.compile(r".*는$"), "ADN.PRS"),
        (re.compile(r".*(ㄹ|을)$"), "ADN.FUT"),
        (re.compile(r".*던$"), "ADN.RET"),
    ],
    "ETN": [(re.compile(r".*(기|ㅁ|음)$"), "NMLZ")],
    "JC": [
        (re.compile(r".*(나|이나|거나|든지|라든가|라든지)$"), "or"),
        (re.compile(r".*(와|과|랑|및)$"), "and"),
    ],
    "JX": [
        (re.compile(r".*(나|이나|라든가|라든지)$"), "or"),
        (re.compile(r".*(은|는)$"), "Topic Marker"),
        (re.compile(r".*(란|이란)$"), "Topic Marker"),
        (re.compile(r".*(은|는|ㄴ)?커녕$"), "far from it"),
    ],
    "JKB": [
        (re.compile(r".*께$"), "Honorific"),
        (re.compile(r".*(으로|로)$"), "towards/by means of/made of/because of/as"),
        (re.compile(r".*(처럼|같이)$"), "like"),
        (re.compile(r".*대로$"), "as/seperately"),
        (re.compile(r".*(으로부터|로부터)$"), "from"),
        (re.compile(r".*(으로서|로서)$"), "as"),
        (re.compile(r".*(으로써|로써)$"), " with/of/as for/becuase of"),
        (re.compile(r".*(이나마|나마)$"), "although it is something"),
        (re.compile(r".*다가$"), "time/place particle ~ in/on/in addition to"),
        (re.compile(r".*(은|는|ㄴ)?커녕$"), "far from it"),
        (re.compile(r".*(와|과)$"), "COM"),
    ],
}
ANY = "*"
COMPOUND_JKB_TO = {
    ("에게", "JKB", "로", "JKB"): "to/towards",
    ("에게", "JKB", "으로", "JKB"): "to",
    ("한테", "JKB", "로", "JKB"): "to",
    ("한테", "JKB", "으로", "JKB"): "to",
    ("께", "JKB", "로", "JKB"): "to",
    ("께", "JKB", "으로", "JKB"): "to",
    ("이", "VCP", "라고", "EC"): "as/even",
    ("이", "VCP", "라고", "EC", "ᆫ", "JX"): "as/even",
    ("이", "VCP", "라고", "EC", "는", "JX"): "as/even",
    ("이", "VCP", "라도", "EC"): "even/if",
    ("이", "VCP", "라야", "EF"): "only if",
    ("이", "VCP", "라야", "EF", "만", "JX"): "only if",
    ("이", "VCP", "라야", "EC"): "only if",
    ("으려", "EC", "야", "JX"): "want to ~ but",
    ("려", "EC", "야", "JX"): "want to ~ but",
    ("을래", "EC", "야", "JX"): "want to ~ but",
    ("ㄹ래", "EC", "야", "JX"): "want to ~ but",
    ("으려", "EC", "다가", "EC"): "inteded to ~ but",
    ("으려", "EC", "도", "JX"): "even if I try to",
    ("려", "EC", "도", "JX"): "even if I try to",
    ("으리라", "EF", "고", "EC"): "will/guess",
    ("고", "EC", "도", "JX"): "even after ~ing / and also",
    ("기", "ETN", "에", "JKB"): "because",
    ("뿐", "NNB", "더러", ANY): "and furthermore",
    # (으)ㄹ수록  → the.more
    ("ᆯ수록", ANY): "the more",
    ("을수록", "EC"): "the more",
    ("ᆫ다", ANY, "거나", "EC"): "for example ~ or ~",
    ("는다", ANY, "거나", "EC"): "for example ~ or ~",
    # (으)ㄹ지라도  → even.though   (지라도 POS 변이 방어)
    ("ᆯ지라도", ANY): "even though",
    ("을지라도", ANY): "even though",
    ("ᆫ다고", "EC"): "as / as it is said",
    # --- advz: 형용사/형용파생 + 게 ---
    (ANY, "VA", "게", "EC"): "ADVZ",  # 예쁘/VA + 게/EC
    (ANY, "XSA", "게", "EC"): "ADVZ",  # 정확/XR + 하/XSA + 게/EC
    # --- so_that: 게 + 사역/결과 트리거 ---
    ("게", "EC", "하", "VV"): "so_that",  # …게 하다
    ("게", "EC", "되", ANY): "so_that",  # …게 되다 (VX/VV 변이 방어)
    ("게", "EC", "만들", "VV"): "so_that",  # …게 만들다
    ("게", "EC", "시키", "VV"): "so_that",  # …게 시키다
    ("ᆫ다", ANY, "기에", ANY): "I heard that ... so ...",
    ("는다", ANY, "기에", "EC"): "I heard that ... so ...",
    ("는다기", ANY, "에", "JKB"): "I heard that ... so ...",
    ("ᆫ다마는", ANY): "but",
    ("ᆫ", "ETM", "바", "NNB"): "because",
    ("는", "ETM", "바", "NNB"): "because",
    ("ᆫ", "ETM", "지", "NNB"): "vague doubt/judgement",
    ("는", "ETM", "지", "NNB"): "vague doubt/judgement",
    ("다가", "EC", "는", "JX"): "caution/switch of actions",
    ("라", ANY, "야", "JX"): "only if",
    ("어", "EC", "주", "VX"): "for someone",  # 수혜
    ("아", "EC", "주", "VX"): "for someone",
    ("여", "EC", "주", "VX"): "for someone",
    ("어", "EC", "버리", "VX"): "completely",  # 완결/유감
    ("아", "EC", "버리", "VX"): "completely",
    ("여", "EC", "버리", "VX"): "completely",
    ("어", "EC", "놓", "VX"): "leave as is",  # 결과 유지
    ("아", "EC", "놓", "VX"): "leave as is",
    ("여", "EC", "놓", "VX"): "leave as is",
    ("으라", "EF", "니", "EF"): "asking back / showing surprise",
    ("시", ANY, "ᆸ시오", "EF"): "Formal Command",
    ("고", "EC", "말", "VX", "고", "EF"): "of course",
    ("ᆫ다", "EF", "던가", "EF"): "Hearsay Question",
    ("는다", "EF", "던가", "EF"): "Hearsay Question",
    ("ᆫ", "EF", "다던데", "EF"): "Hearsay Remark",
    ("는", "EF", "다던데", "EF"): "Hearsay Remark",
    ("달", "VX", "오", ANY): "please / give me / Soft Statement",
    ("다", "EC", "이", "VCP", "오", "EF"): "please / give me / Soft Statement",
    ("던", "ETM", "데", "NNB"): "recollection",
    ("을", "ETM", "것", "NNB", "이", "JKS"): "promise ~ like futures",
    ("을", "ETM", "거", "NNB", "ᆯ", ANY): "I guess / I should have",
    ("자라", "VV", "니까", "EC"): "Emphatic statement",
    ("려", "EC", "ᆸ니까", ANY): "Would you~?",
    ("으려", ANY, "ᆸ니다", ANY): "I would like to~",
    ("으라", "EF", "면서", "EF"): "You said that~",
    ("으라면", ANY, "서", ANY): "You said that~",
    ("ᆫ", "ETM", "걸", "NNB", "ᆯ", ANY): "I guess / Actually",
    ("은", "ETM", "걸", "NNB", "ᆯ", ANY): "I guess / Actually",
    ("ᆫ", "ETM", "거", "NNB", "ᆯ", ANY): "I guess / Actually",
    ("은", "ETM", "거", "NNB", "ᆯ", ANY): "I guess / Actually",
}


################################
# 2) Kiwi morph tokenize
################################
def kiwi_morphs(kiwi, text: str):
    res = kiwi.analyze(text, top_n=1)[0]
    morphs = res[0] if isinstance(res, tuple) else res

    tokens, xpos, spans, lemmas = [], [], [], []
    for m in morphs:
        form = getattr(m, "form", str(m))
        lemma = getattr(m, "lemma", form)
        tag = getattr(m, "tag", "")
        start = getattr(m, "start", 0)
        L = getattr(m, "length", None) or getattr(m, "len", None) or len(form)
        end = start + L

        # EF+JX('요') 분리 규칙(옵션)
        if form.endswith("요") and ("+JX" in tag or tag.startswith("EF")):
            stem, stem_tag, stem_end = (
                form[:-1],
                (tag.split("+")[0] if "+" in tag else "EF"),
                end - 1,
            )
            if stem_end > start:
                tokens.append(stem)
                xpos.append(stem_tag)
                spans.append((start, stem_end))
                lemmas.append(lemma)
            tokens.append("요")
            xpos.append("JX")
            spans.append((stem_end, end))
            lemmas.append("요")  # lemma 분리 전략 필요시 조정
        else:
            tokens.append(form)
            xpos.append(tag)
            spans.append((start, end))
            lemmas.append(lemma)
    return tokens, xpos, spans, lemmas


################################
# 3) Parse with SuPar (형태소 단위) parser.predict는 CPU 기반이기 때문에 GPU tensor가 들어오면 PyTorch가 copy를 떠서 CPU에 얹고 그게 루프 돌때마다 GPU에 남는 캐시로 쌓이는것
################################
def parse_dep(parser, tokens):
    dataset = parser.predict([tokens], verbose=False)

    # words
    words = dataset.words[0]

    # upos (없을 수도 있음)
    upos = None
    if hasattr(dataset, "upos"):
        upos0 = dataset.upos[0]
        if hasattr(upos0, "tolist"):
            upos = upos0.tolist()
        else:
            upos = upos0

    # arcs
    arcs0 = dataset.arcs[0]
    if hasattr(arcs0, "tolist"):
        arcs = arcs0.tolist()
    else:
        arcs = arcs0

    # rels
    rels0 = dataset.rels[0]
    if hasattr(rels0, "tolist"):
        rels = rels0.tolist()
    else:
        rels = rels0

    return words, upos, arcs, rels


################################
# 5) 어절 그룹핑 (문자 오프셋 기반)
################################
def split_eojeols(text: str):
    parts = []
    for m in re.finditer(r"\S+", text):
        s, e, frag = m.span()[0], m.span()[1], m.group(0)
        if frag and frag[-1] in ".,?!;:'\"’”)]}":
            if e - 1 > s:
                parts.append((s, e - 1, frag[:-1]))
            parts.append((e - 1, e, frag[-1]))
        else:
            parts.append((s, e, frag))
    return parts


def group_by_eojeol(text, tokens, spans):
    eoj, groups, i = split_eojeols(text), [], 0
    for es, ee, surf in eoj:
        start_morph_idx = i
        while i < len(spans) and spans[i][0] < ee:
            i += 1
        groups.append({"surface": surf, "morph_start": start_morph_idx, "morph_end": i})
    return groups


def render_eojeol_row(groups, N):
    items = []
    for g in groups:
        s = g["morph_start"]
        e = g["morph_end"] - 1
        items.append(
            f"<div class='ejitem' style='grid-column:{s+1}/{e+2}'>"
            f"  <div class='ejchip'>{g['surface']}</div>"
            f"</div>"
        )
    # 래퍼 제거: 순수 셀만 리턴
    return "".join(items)


def map_eojeol_spans_to_morph(spans_ej, groups):
    spans_m = []
    for lab, a, b in spans_ej:
        s = groups[a]["morph_start"]
        e = groups[b]["morph_end"] - 1  # ★ 닫힌 구간
        spans_m.append((lab, s, e))
    return spans_m


################################
# 6) 형태소→어절로 의존구조 압축
################################
# 어절단위 트리에서 절/구(span)계산 -> 시각화

from typing import List, Set, Dict, Tuple, Optional
from dataclasses import dataclass
from functools import lru_cache
import re


# ============================================================================
# 상수 정의
# ============================================================================


class RelationSets:
    """의존 관계 집합"""

    # VP 확장 허용
    ALLOW_VP = {
        "aux",
        "aux:pass",
        "aux:caus",
        "cop",
        "fixed",
        "flat",
        "compound",
        "compound:vv",
        "dep",
    }

    # VP 확장 차단
    BLOCK_VP = {
        "nsubj",
        "csubj",
        "nsubj:pass",
        "obj",
        "iobj",
        "obl",
        "nmod",
        "advmod",
        "amod",
        "acl",
        "acl:relcl",
        "conj",
        "cc",
        "appos",
        "mark",
        "case",
        "det",
        "punct",
    }

    # 절 관계
    CLAUSE_RELS = {"advcl", "ccomp", "xcomp"}

    # 등위 관계
    COORD_RELS = {"conj", "parataxis"}

    # 관형절 관계
    ADJ_CLAUSE = {"acl", "acl:relcl", "amod"}


class MorphTags:
    """형태소 태그"""

    VERBAL = ("VV", "VA", "VX", "VCP", "VCN")
    VERBAL_EXT = VERBAL + ("EP", "EC", "ETM", "XSV", "XSA")
    NOMINAL = ("NNG", "NNP", "NNB", "NP", "NR", "SL", "SN", "XPN", "XSN")

    # 인용 표지
    TRUE_QUOTES = ("라고", "다고", "냐고", "자고", "라며", "라니까")
    STRIP_CHARS = "\"'.,?!:;()[]{}"


class SpanLabels:
    """스팬 레이블"""

    MAIN = "Main Clause"
    SUB = "Subordinate Clause"
    SENT = "Sentence"

    VP = "Verb Phrase"
    VP_SUB = "Verb Phrase (Subordinate)"

    AP = "Adjectival Phrase"

    ADVP = "Adverbial Phrase"
    ADVP_SUB = "Adverbial Phrase (Subordinate)"

    SUBJ = "Subject Phrase"
    SUBJ_SUB = "Subject Phrase (Subordinate)"

    OBJ = "Object Phrase"
    OBJ_SUB = "Object Phrase (Subordinate)"

    COMP = "Complement Phrase"
    COMP_SUB = "Complement Phrase (Subordinate)"

    TOPIC = "Topic Phrase"

    DIRECT_Q = "Direct Quotation"
    INDIRECT_Q = "Indirect Quotation"


# ============================================================================
# 유틸리티 클래스
# ============================================================================


@dataclass(frozen=True)
class EojeolGroup:
    """어절 그룹 정보"""

    surface: str
    morph_start: int
    morph_end: int

    @classmethod
    def from_dict(cls, d: dict):
        return cls(d["surface"], d["morph_start"], d["morph_end"])


class DependencyGraph:
    """의존 구조 그래프 (캐싱 포함)"""

    def __init__(self, heads: List[int], rels: List[str]):
        self.N = len(heads)
        self.heads = heads
        self.rels = [r.split(":", 1)[0] for r in rels]

        # 자식 노드 매핑
        self.children: Dict[int, List[int]] = self._build_children()

        # 서브트리 캐시
        self._subtree_cache: Dict[int, frozenset] = {}

    def _build_children(self) -> Dict[int, List[int]]:
        children = {i: [] for i in range(self.N + 1)}  # 모든 노드 초기화
        for i, h in enumerate(self.heads, start=1):
            children[h].append(i)
        return children

    def get_children(self, node: int) -> List[int]:
        return self.children.get(node, [])

    def subtree(self, node: int) -> frozenset:
        """노드를 루트로 하는 서브트리 (캐싱)"""
        if node in self._subtree_cache:
            return self._subtree_cache[node]

        # === 범위 체크 ===
        if not (1 <= node <= self.N):
            return frozenset()

        result = set()
        stack = [node]
        while stack:
            u = stack.pop()
            if u in result:
                continue
            result.add(u)

            # === 완전한 children 접근
            if u in self.children:
                stack.extend(self.children[u])

        frozen = frozenset(result)
        self._subtree_cache[node] = frozen
        return frozen

    def get_rel(self, node: int) -> str:
        if not (1 <= node <= self.N):
            return ""
        return self.rels[node - 1]

    def get_head(self, node: int) -> int:
        if not (1 <= node <= self.N):
            return 0
        return self.heads[node - 1]


class MorphAnalyzer:
    """형태소 분석 헬퍼"""

    def __init__(self, groups: List[dict], xpos: List[str], tokens: List[str] = None):
        self.groups = [EojeolGroup.from_dict(g) for g in groups]
        self.xpos = xpos
        self.tokens = tokens or []

        # 캐시
        self._tag_cache: Dict[int, Tuple[str, ...]] = {}

    def get_tags(self, ej_idx: int) -> Tuple[str, ...]:
        """어절의 형태소 태그들"""
        if ej_idx in self._tag_cache:
            return self._tag_cache[ej_idx]

        g = self.groups[ej_idx - 1]
        tags = tuple(
            self.xpos[k]
            for k in range(g.morph_start, g.morph_end)
            if k < len(self.xpos)
        )
        self._tag_cache[ej_idx] = tags
        return tags

    def has_tag(self, ej_idx: int, prefix: str) -> bool:
        return any(t.startswith(prefix) for t in self.get_tags(ej_idx))

    def is_verbal(self, ej_idx: int) -> bool:
        tags = self.get_tags(ej_idx)
        return any(any(t.startswith(p) for p in MorphTags.VERBAL) for t in tags)

    def is_verbal_extended(self, ej_idx: int) -> bool:
        tags = self.get_tags(ej_idx)
        return any(any(t.startswith(p) for p in MorphTags.VERBAL_EXT) for t in tags)

    def is_nominal(self, ej_idx: int) -> bool:
        tags = self.get_tags(ej_idx)
        return any(any(t.startswith(p) for p in MorphTags.NOMINAL) for t in tags)

    def get_surface(self, ej_idx: int) -> str:
        return self.groups[ej_idx - 1].surface

    def has_JKB(self, ej_idx: int) -> bool:
        return self.has_tag(ej_idx, "JKB")

    def has_JKS(self, ej_idx: int) -> bool:
        return self.has_tag(ej_idx, "JKS")

    def has_JKC(self, ej_idx: int) -> bool:
        return self.has_tag(ej_idx, "JKC")

    def has_JKO(self, ej_idx: int) -> bool:
        return self.has_tag(ej_idx, "JKO")

    def has_JKG(self, ej_idx: int) -> bool:
        return self.has_tag(ej_idx, "JKG")  # 관형격 ‘의’

    def has_JX(self, ej_idx: int) -> bool:
        return self.has_tag(ej_idx, "JX")

    def has_ETM(self, ej_idx: int) -> bool:
        return self.has_tag(ej_idx, "ETM")

    def has_MM(self, ej_idx: int) -> bool:
        return self.has_tag(ej_idx, "MM")

    def is_topic(self, ej_idx: int) -> bool:
        """토픽 표지 (은/는)"""
        surf = self.get_surface(ej_idx)
        return self.has_JX(ej_idx) and (surf.endswith("은") or surf.endswith("는"))

    def is_number_counter(self, ej_idx: int) -> bool:
        # 수사/수량(엔진마다 SN/NR/NUM 등)
        return self.has_tag(ej_idx, "SN") or self.has_tag(ej_idx, "NR")

    def has_any_case(self, ej_idx: int, tag_set: set[str]) -> bool:
        tags = self.get_tags(ej_idx)  # 예: ["NNG", "JKS"]
        # 정확 일치
        if any(t in tag_set for t in tags):
            return True
        # 세분 태그 대응 (JKB-*, JKS-*)
        return any(self.has_tag(ej_idx, base) for base in tag_set)


# ============================================================================
# 인용 구문 탐지
# ============================================================================


class QuotationDetector:
    """직접/간접 인용 탐지"""

    def __init__(
        self,
        morph: MorphAnalyzer,
        raw_text: str = None,
        morph_char_spans: List[Tuple[int, int]] = None,
    ):
        self.morph = morph
        self.raw_text = raw_text
        self.morph_char_spans = morph_char_spans or []

    def _forms_tags_of(self, ej_idx: int):
        g = self.morph.groups[ej_idx - 1]
        forms, tags = [], []
        for k in range(g.morph_start, g.morph_end):
            if k >= len(self.morph.xpos):
                continue
            t = self.morph.xpos[k]
            f = self.morph.tokens[k] if k < len(self.morph.tokens) else ""
            # 따옴표/기호 제거
            f = f.strip(MorphTags.STRIP_CHARS)
            forms.append(f)
            tags.append(t)
        return forms, tags

    def is_indirect_marker(self, ej_idx: int) -> bool:
        """간접인용 판단"""
        if ej_idx <= 0:
            return False

        forms, tags = self._forms_tags_of(ej_idx)

        # === 인용 패턴 직접 체크 ===
        for f, t in zip(forms, tags):
            # JQ/JKQ 태그
            if t.startswith(("JKQ", "JQ")) and f in {
                "고",
                "라고",
                "다고",
                "냐고",
                "자고",
            }:
                return True

            # EC 태그 + 인용 패턴 (핵심!)
            if t.startswith("EC") and f in {"라고", "다고", "냐고", "자고"}:
                return True

        # === '고'만 있는 경우 (보수적 체크) ===
        Q_ENDERS = {"다", "라", "냐", "자"}

        has_simple_go = any(
            t.startswith(("JKQ", "JQ", "EC")) and f == "고" for f, t in zip(forms, tags)
        )

        if not has_simple_go:
            return False

        # 같은 어절에 EF/EC + {다,라,냐,자}
        for f, t in zip(forms, tags):
            if t.startswith(("EF", "EC")) and f in Q_ENDERS:
                return True

        # 직전 어절에 EF/EC + {다,라,냐,자}
        prev_idx = ej_idx - 1
        if prev_idx >= 1:
            p_forms, p_tags = self._forms_tags_of(prev_idx)
            if any(
                t.startswith(("EF", "EC")) and f in Q_ENDERS
                for f, t in zip(p_forms, p_tags)
            ):
                return True

        return False

    def clause_has_indirect(self, nodes: Set[int]) -> bool:
        """절 내부에 간접인용 표지가 있는지"""
        return any(self.is_indirect_marker(ej) for ej in nodes)

    def find_direct_quotes(self) -> List[Tuple[str, int, int]]:
        """직접인용 스팬 추출 (따옴표 기반)"""
        if not self.raw_text or not self.morph_char_spans:
            return []

        # 따옴표 쌍 매칭
        PAIRS = [('"', '"'), ("'", "'"), ("「", "」"), ("『", "』")]
        SYMM = {'"', "'"}

        char_spans = self._match_quote_pairs(PAIRS, SYMM)

        # 문자 범위 → 어절 범위
        return self._map_char_to_eojeol(char_spans)

    def _match_quote_pairs(self, pairs, symm):
        """따옴표 쌍 매칭"""
        openers = {o for o, _ in pairs}
        closer_of = {c: o for o, c in pairs}
        stacks = {o: [] for o, _ in pairs}
        sym_stacks = {s: [] for s in symm}

        char_spans = []
        for i, ch in enumerate(self.raw_text):
            # 대칭 따옴표
            if ch in symm:
                if sym_stacks[ch]:
                    s = sym_stacks[ch].pop()
                    if i > s + 1:
                        char_spans.append((s + 1, i))
                else:
                    sym_stacks[ch].append(i)
                continue

            # 비대칭 쌍
            if ch in openers:
                stacks[ch].append(i)
            elif ch in closer_of:
                o = closer_of[ch]
                if stacks[o]:
                    s = stacks[o].pop()
                    if i > s + 1:
                        char_spans.append((s + 1, i))

        return char_spans

    def _map_char_to_eojeol(self, char_spans):
        """문자 범위 → 어절 범위"""
        M = len(self.morph_char_spans)
        morph2ej = [0] * M
        for ej_id, g in enumerate(self.morph.groups, 1):
            for k in range(g.morph_start, g.morph_end):
                if k < M:
                    morph2ej[k] = ej_id

        results = []
        for cs, ce in char_spans:
            covered = set()
            for k, (ms, me) in enumerate(self.morph_char_spans):
                if ms < ce and me > cs:  # overlap
                    ej = morph2ej[k]
                    if ej:
                        covered.add(ej)

            if covered:
                s_ej = min(covered) - 1
                e_ej = max(covered) - 1
                results.append((SpanLabels.DIRECT_Q, s_ej, e_ej))

        return results


# ============================================================================
# 절 추출 로직
# ============================================================================


class ClauseExtractor:
    """절 추출 (종속절/관형절/부사절)"""

    def __init__(
        self, graph: DependencyGraph, morph: MorphAnalyzer, quote_det: QuotationDetector
    ):
        self.graph = graph
        self.morph = morph
        self.quote_det = quote_det

        # 절 정보 저장
        self.clause_roots: List[int] = []
        self.clause_nodes: Dict[int, Set[int]] = {}
        self.clause_kind: Dict[int, str] = {}  # "adj", "sub", "quote_indirect"

    def extract_all_clauses(self) -> List[Tuple[str, int, int]]:
        """모든 절 추출"""
        # 1) 절 루트 수집
        self.clause_roots = self._collect_clause_roots()

        # 2) 각 절의 노드 범위 계산
        for idx, root in enumerate(self.clause_roots):
            nodes = self._get_clause_nodes(root, idx)
            self.clause_nodes[root] = nodes

            # 절 종류 판단
            kind = self._determine_clause_kind(root, nodes)
            self.clause_kind[root] = kind

        # 3) 스팬 생성
        return self._create_clause_spans()

    def _collect_clause_roots(self) -> List[int]:
        roots = []

        for i in range(1, self.graph.N + 1):
            head = self.graph.get_head(i)
            rel = self.graph.get_rel(i)

            if head == 0:
                continue

            # 1. UD 절 라벨
            if rel in RelationSets.CLAUSE_RELS:
                if rel == "advcl":
                    if self.morph.has_MM(i):
                        continue
                    if not self.morph.is_verbal(i):
                        continue
                roots.append(i)
                continue

            # 2. EC + 동사형
            if self.morph.is_verbal(i) and self.morph.has_tag(i, "EC"):
                if rel not in {"advmod", "amod", "det"}:
                    roots.append(i)
                continue

            # 3. ETM + 동사형
            if self.morph.is_verbal(i) and self.morph.has_ETM(i):

                # === 명사절 패턴(ETM + NNB) → root로 잡지 않음 ===
                head_ej = self.graph.get_head(i)
                if head_ej > 0:
                    tags_head = self.morph.get_tags(head_ej)
                    # head 가 NNB = '줄', '것', '데', '바', '뿐' 등 → 명사절
                    if any(t.startswith("NNB") for t in tags_head):
                        continue  # 🔥 명사절은 절 root 제거

                # === 그 외(진짜 관형절)만 root로 인정 ===
                if head_ej == i:
                    continue
                if self.graph.get_rel(i) == "flat":
                    continue

                roots.append(i)
                continue

            # 4. 인용 표지
            if self.quote_det.is_indirect_marker(i):
                roots.append(i)

        return sorted(set(roots))

    def _get_clause_nodes(self, root: int, idx: int) -> Set[int]:
        """절의 노드 집합 계산"""
        # 1) 서브트리 기본
        nodes = set(self.graph.subtree(root))

        # 2) 등위절 제거
        nodes = self._strip_coordination(nodes, root)

        # 3) 관형절 특수 처리
        rel = self.graph.get_rel(root)
        if rel.startswith("acl"):
            nodes = self._adjust_for_adj_clause(root, nodes)

        # 4) 선행 수식어 흡수
        nodes = self._absorb_preposed_modifiers(root, nodes)

        # 5) 경계 조정
        nodes = self._adjust_boundaries(root, nodes, idx)

        return nodes

    def _strip_coordination(self, nodes: Set[int], head: int) -> Set[int]:
        """등위절 가지 제거"""
        result = nodes.copy()
        for child in self.graph.get_children(head):
            rel = self.graph.get_rel(child)
            if rel in RelationSets.COORD_RELS and child > head:
                result -= self.graph.subtree(child)
        return result

    def _adjust_for_adj_clause(self, root: int, nodes: Set[int]) -> Set[int]:
        """관형절 조정: head 명사 제외"""
        head = self.graph.get_head(root)
        if head <= 0:
            return nodes

        result = nodes.copy()
        result.discard(head)

        # 해당자식 노드만 result.discard(ch)로 뺘가
        for ch in self.graph.get_children(head):
            rel = self.graph.get_rel(ch)
            if rel in {"case", "det", "fixed", "flat", "compound"}:
                result.discard(ch)

        return result

    def _absorb_preposed_modifiers(self, root: int, nodes: Set[int]) -> Set[int]:
        """선행 수식어 흡수"""
        if not nodes:
            return nodes

        left_bound = min(nodes)
        parent = self.graph.get_head(root)
        if parent <= 0:
            return nodes

        is_quote = self.quote_det.is_indirect_marker(root)
        result = nodes.copy()

        for sibling in self.graph.get_children(parent):
            if sibling == root or sibling >= left_bound:
                continue

            rel = self.graph.get_rel(sibling)

            # 조건 판단
            is_advmod_obl = rel in {"advmod", "obl"}
            is_quote_clause = is_quote and rel in RelationSets.CLAUSE_RELS
            is_nmod_jkb = rel == "nmod" and self.morph.has_JKB(sibling)
            is_topic = self.morph.is_topic(sibling)

            if not (is_advmod_obl or is_quote_clause or is_nmod_jkb or is_topic):
                continue

            # 연결 확인
            head_s = self.graph.get_head(sibling)
            linked = (
                head_s == root or head_s in nodes or (is_quote and head_s == parent)
            )

            if linked:
                result.add(sibling)

        return result

    def _adjust_boundaries(self, root: int, nodes: Set[int], idx: int) -> Set[int]:
        """절 경계 조정 (쉼표, 등위, 다음 절)"""
        if not nodes:
            return nodes

        # 인용절은 경계 조정 스킵
        is_quote = self.quote_det.is_indirect_marker(
            root
        ) or self.quote_det.clause_has_indirect(nodes)

        if is_quote:
            return nodes

        left = min(nodes)
        right = max(nodes)

        # 1) 내부 등위절 컷
        for v in nodes:
            rel = self.graph.get_rel(v)
            if rel not in RelationSets.COORD_RELS:
                continue
            v_min = min(self.graph.subtree(v))
            if v_min > left:
                right = min(right, v_min - 1)

        # 2) 내부 쉼표 컷
        for ej in nodes:
            rel = self.graph.get_rel(ej)
            surf = self.morph.get_surface(ej)
            if rel == "punct" and surf in {",", "，"}:
                if ej < right:
                    right = min(right, ej - 1)

        # 3) 다음 절 시작점 컷 (거리 충분할 때만)
        if idx + 1 < len(self.clause_roots):
            next_root = self.clause_roots[idx + 1]
            right = min(right, next_root - 1)

        # 범위 재계산
        return {ej for ej in nodes if left <= ej <= right}

    def _determine_clause_kind(self, root: int, nodes: Set[int]) -> str:
        """절 종류 판단 (관형절/부사절/명사절/인용절)"""

        # === 0) 간접인용 ===
        has_indirect = self.quote_det.clause_has_indirect(nodes)
        if has_indirect:
            return "quote_indirect"

        # === 1) 명사절인지 먼저 체크 ===
        # 조건: 절의 rightmost node가 NNB(줄/것/데/바/뿐 등)
        last = max(nodes)
        tags_last = self.morph.get_tags(last)

        if any(t.startswith("NNB") for t in tags_last):
            # 관형사형(ETM)이 절 내부에 존재해야 명사절
            if any(self.morph.has_ETM(ej) for ej in nodes):
                return "nominal"

        # === 2) 관형절 ===
        rel = self.graph.get_rel(root)
        if rel.startswith("acl"):
            return "adj"

        # ETM이 있으면 관형절로 승격
        if rel in {"advcl", "ccomp", "xcomp"}:
            if any(self.morph.has_ETM(ej) for ej in nodes):
                return "adj"

        # === 3) 기본은 종속절 ===
        return "sub"

    def _create_clause_spans(self) -> List[Tuple[str, int, int]]:
        """절 스팬 생성"""
        spans = []

        for root in self.clause_roots:
            nodes = self.clause_nodes[root]
            if not nodes:
                continue

            kind = self.clause_kind[root]
            s, e = min(nodes) - 1, max(nodes) - 1

            # 간접인용
            if kind == "quote_indirect":
                spans.append((SpanLabels.INDIRECT_Q, s, e))
                spans.append((SpanLabels.SUB, s, e))
                continue

            if kind == "nominal":
                continue

            if kind == "sub" and self._is_plain_go_coord(nodes):
                continue

            spans.append((SpanLabels.SUB, s, e))

        return spans

    def _is_plain_go_coord(self, nodes: Set[int]) -> bool:
        """-고 등위절 판단 (간접인용 아닐 때)"""
        # 인용 표지 있으면 등위 아님
        if any(self.quote_det.is_indirect_marker(ej) for ej in nodes):
            return False

        # 쉼표 있으면 등위 아님
        for ej in nodes:
            rel = self.graph.get_rel(ej)
            surf = self.morph.get_surface(ej)
            if rel == "punct" and surf in {",", "，"}:
                return False

        # EC가 '-고'만 있는지 확인
        has_ec = False
        for ej in nodes:
            g = self.morph.groups[ej - 1]
            for k in range(g.morph_start, g.morph_end):
                if k >= len(self.morph.xpos):
                    continue
                tag = self.morph.xpos[k]
                if not tag.startswith("EC"):
                    continue

                has_ec = True
                form = self.morph.tokens[k] if k < len(self.morph.tokens) else ""
                form = form.strip(MorphTags.STRIP_CHARS)
                if form not in {"고", "고요"}:
                    return False

        return has_ec


# ============================================================================
# 메인 추출기
# ============================================================================


class KoreanSpanExtractor:
    """한국어 구문 스팬 추출기 (전체)"""

    def __init__(
        self,
        words_ej,
        heads_ej,
        rels_ej,
        groups,
        xpos,
        tokens=None,
        morph_char_spans=None,
        raw_text=None,
        include_subordinate_obj=True,
    ):

        self.N = len(words_ej)
        self.include_sub_obj = include_subordinate_obj

        # 핵심 컴포넌트
        self.graph = DependencyGraph(heads_ej, rels_ej)
        self.morph = MorphAnalyzer(groups, xpos, tokens)
        self.quote_det = QuotationDetector(self.morph, raw_text, morph_char_spans)
        self.clause_ext = ClauseExtractor(self.graph, self.morph, self.quote_det)

        # 결과 저장
        self.spans: List[Tuple[str, int, int]] = []

    def extract(self) -> List[Tuple[str, int, int]]:
        """전체 추출 파이프라인"""
        # 루트 확인
        if not any(h == 0 for h in self.graph.heads):
            return []

        # 1) 직접인용
        self.spans.extend(self.quote_det.find_direct_quotes())

        # 2) 종속절
        self.spans.extend(self.clause_ext.extract_all_clauses())
        sub_clauses = self.clause_ext.extract_all_clauses()
        print(
            f"종속절 탐지 결과: {sub_clauses}"
        )  # 여기서 비어있어야 하는데 뭔가 나올 것

        # 3) 주절
        self._extract_main_clause()

        # 4) 구문 (VP, AP, ADVP 등)
        self._extract_phrases()

        # 5) 정리
        return self._deduplicate()

    def _extract_main_clause(self):
        """주절 추출"""
        # 종속절 노드 합집합
        sub_nodes = set()
        for nodes in self.clause_ext.clause_nodes.values():
            sub_nodes.update(nodes)

        all_nodes = set(range(1, self.N + 1))

        # === Root 찾기 (먼저) ===
        root = None
        for i in range(1, self.N + 1):
            if self.graph.get_head(i) == 0:
                root = i
                break

        if not root:
            self.spans.append((SpanLabels.SENT, 0, self.N - 1))
            return

        # === Root는 종속절에서 제외 ===
        sub_nodes.discard(root)

        main_nodes = all_nodes - sub_nodes

        if not main_nodes:
            self.spans.append((SpanLabels.SENT, 0, self.N - 1))
            return

        # 주절 노드 계산 (등위 포함)
        main_nodes = self._grow_with_coord(root) - sub_nodes
        main_nodes.add(root)  # Root는 반드시 포함

        # 문장부호 제외
        content = [i for i in main_nodes if self.graph.get_rel(i) != "punct"]
        if content:
            s, e = min(content) - 1, max(content) - 1
        else:
            s, e = 0, self.N - 1

        # 레이블
        has_sub_span = any(lab == SpanLabels.SUB for lab, _, _ in self.spans)
        label = SpanLabels.MAIN if has_sub_span else SpanLabels.SENT
        self.spans.append((label, s, e))

        # 주절 구문들
        self._extract_main_phrases(root, main_nodes)

        # === Root VP 강제 추가 ===
        if self.morph.is_verbal(root):
            has_root_vp = any(
                lab in {SpanLabels.VP, SpanLabels.VP_SUB}
                and s == root - 1
                and e == root - 1  # ← 정확히 일치
                for lab, s, e in self.spans
            )
            if not has_root_vp:
                self.spans.append((SpanLabels.VP, root - 1, root - 1))

    def _find_main_root(self, sub_nodes: Set[int]) -> int:
        """주절 루트 찾기"""
        # 절 밖 동사
        clause_union = set()
        for nodes in self.clause_ext.clause_nodes.values():
            clause_union.update(nodes)

        # ① EF + 동사 (절 밖)
        cands1 = [
            i
            for i in range(1, self.N + 1)
            if i not in clause_union
            and self.morph.is_verbal(i)
            and self.morph.has_tag(i, "EF")
        ]
        if cands1:
            return max(cands1)

        # ② 동사 (절 밖)
        cands2 = [
            i
            for i in range(1, self.N + 1)
            if i not in clause_union and self.morph.is_verbal(i)
        ]
        if cands2:
            return max(cands2)

        # ③ EF + 동사 (전체)
        cands3 = [
            i
            for i in range(1, self.N + 1)
            if self.morph.is_verbal(i) and self.morph.has_tag(i, "EF")
        ]
        if cands3:
            return max(cands3)

        # ④ fallback: 의존 루트
        for i in range(1, self.N + 1):
            if self.graph.get_head(i) == 0:
                return i

        return 1

    def _grow_with_coord(self, root: int) -> Set[int]:
        """등위절 포함 확장"""
        result = set(self.graph.subtree(root))
        rel = self.graph.get_rel(root)

        # root가 등위이면 head와 형제들도 포함
        if rel in RelationSets.COORD_RELS:
            head = self.graph.get_head(root)
            if head > 0:
                result |= self.graph.subtree(head)
                for sibling in self.graph.get_children(head):
                    if self.graph.get_rel(sibling) in RelationSets.COORD_RELS:
                        result |= self.graph.subtree(sibling)
        else:
            # root의 등위 자식들 포함
            for child in self.graph.get_children(root):
                if self.graph.get_rel(child) in RelationSets.COORD_RELS:
                    result |= self.graph.subtree(child)

        return result

    def _extract_main_phrases(self, root: int, main_nodes: Set[int]):
        """주절 구문 추출 (VP, 주어, 목적어 등)"""
        # VP
        vp_nodes = self._expand_vp(root, main_nodes)
        if vp_nodes:
            s, e = min(vp_nodes) - 1, max(vp_nodes) - 1
            self.spans.append((SpanLabels.VP, s, e))

        # === 등위절 VP 추가 ===
        for i in main_nodes:
            if self.graph.get_rel(i) in RelationSets.COORD_RELS:
                if self.morph.is_verbal(i):
                    # 이미 VP에 포함되어 있는지 확인
                    has_vp = any(
                        lab == SpanLabels.VP and s <= i - 1 <= e
                        for lab, s, e in self.spans
                    )
                    if not has_vp:
                        self.spans.append((SpanLabels.VP, i - 1, i - 1))

        # 주어
        self._extract_subject(main_nodes, SpanLabels.SUBJ)

        # 목적어
        self._extract_object(main_nodes, SpanLabels.OBJ)

        # 보어
        self._extract_complement(root, main_nodes, False)

        # 부사구
        self._extract_adverbial(main_nodes, "")

    def _extract_phrases(self):
        """종속절 구문 + 관형구/부사구/토픽"""
        # 종속절 VP
        for root in self.clause_ext.clause_roots:
            nodes = self.clause_ext.clause_nodes[root]
            kind = self.clause_ext.clause_kind[root]

            # VP
            vp_nodes = self._expand_vp(root, nodes)
            if vp_nodes:
                s, e = min(vp_nodes) - 1, max(vp_nodes) - 1
                self.spans.append((SpanLabels.VP_SUB, s, e))

            # 주어
            self._extract_subject(nodes, SpanLabels.SUBJ_SUB)

            # 목적어
            if self.include_sub_obj:
                self._extract_object(nodes, SpanLabels.OBJ_SUB)

            # 보어
            self._extract_complement(root, nodes, True)

            # 부사구
            self._extract_adverbial(nodes, "")

        # 형용사구
        self._extract_adjectival()

        # 토픽
        self._extract_topic()

    def _expand_vp(self, seed: int, allowed: Set[int]) -> Set[int]:
        """VP 확장"""
        result = {seed}
        stack = [seed]

        while stack:
            u = stack.pop()
            for v in self.graph.get_children(u):
                if v not in allowed or v in result:
                    continue

                rel = self.graph.get_rel(v)

                # 차단 관계
                if rel in RelationSets.BLOCK_VP:
                    continue

                # 허용 관계 + 동사형 체크
                if rel in RelationSets.ALLOW_VP or rel.startswith(("aux", "cop")):
                    if self.morph.is_verbal_extended(v):
                        result.add(v)
                        stack.append(v)

        return result

    def _extract_subject(self, nodes: Set[int], label: str):
        """주어 추출"""
        for i in sorted(nodes):
            if not self.morph.has_JKS(i):
                continue

            # NP 확장
            np_nodes = self._grow_np(i, nodes)
            if np_nodes:
                s, e = min(np_nodes) - 1, max(np_nodes) - 1
                self.spans.append((label, s, e))

    def _grow_np(self, seed: int, allowed: Set[int]) -> Set[int]:
        """명사구 확장"""
        KEEP = {"case", "det", "fixed", "flat", "compound", "nummod", "clf"}
        result = {seed}
        stack = [seed]

        while stack:
            u = stack.pop()
            for v in self.graph.get_children(u):
                if v not in allowed or v in result:
                    continue
                if self.graph.get_rel(v) in KEEP:
                    result.add(v)
                    stack.append(v)

        return result

    def _extract_object(self, nodes: Set[int], label: str):
        """목적어 추출"""
        for i in sorted(nodes):
            if self.graph.get_rel(i) != "obj":
                continue
            if not self.morph.has_JKO(i):
                continue

            # NP 확장
            np_nodes = self._grow_np(i, nodes)
            if np_nodes:
                s, e = min(np_nodes) - 1, max(np_nodes) - 1
                self.spans.append((label, s, e))

    def _extract_complement(self, root: int, nodes: Set[int], is_sub: bool):
        """보어 추출 (VV - 되다 / VCN - 아니다)"""

        # --- 0) 노드 범위 가드 (1-based) ---
        n = len(self.morph.groups)
        nodes = {ej for ej in nodes if 1 <= ej <= n}  # 0이나 음수 섞여 있으면 삭제

        if not nodes:
            return
        # --- 되다/아니다 찾기 ---
        preds = []
        for ej in nodes:
            surf = self.morph.get_surface(ej)
            tags = self.morph.get_tags(ej)
            is_become = any(t.startswith("VV") for t in tags) and "되" in surf
            is_not = any(t.startswith("VCN") for t in tags)
            if is_become or is_not:
                preds.append(ej)

        if not preds:
            return

        pred = max(preds)  # 가장 오른쪽 서술어를 기본으로

        # 보어 후보 찾기 : JKC 우선, 없으면 JKS
        jkc = [
            ej for ej in nodes if self.morph.has_JKC(ej) and ej < pred
        ]  # 보격(JKC) 우선’인가? 한국어에서 보어는 전통적으로 보격조사로 표지되는 게 정석、 ej < pred 조건: 보어는 보통 서술핵 왼쪽에 온다(기본어순). 오른쪽에 있는 조사 후보는 배제
        jks = [
            ej for ej in nodes if self.morph.has_JKS(ej) and ej < pred
        ]  # 다만 태그셋/분석기 차이로 JKC가 없거나 주격으로 실현되는 경우가 있어 JKS 폴백

        comp_ej = (
            max(jkc) if jkc else (max(jks) if jks else None)
        )  # 보격조사(JKC) 또는 주격조사(JKS)가 붙어있는 어절의 index
        if not comp_ej:
            return

        right_preds = [p for p in preds if p > comp_ej]
        if right_preds:
            pred = min(right_preds)

        def _is_np_continuation(ej: int) -> bool:
            # comp_ej 자체는 제외 (이미 격조사 포함)
            if ej == comp_ej:
                return False
            # 명사구를 이어갈 수 있는 어절인지 판단
            if self.morph.has_any_case(ej, {"JX", "JKS", "JKO", "JKB", "JKQ", "JKC"}):
                return False
            # 명사/수사/관형/의격(JKG) 구성은 허용
            return (
                self.morph.is_nominal(ej)  # N*, NR 등
                or self.morph.has_JKG(ej)  # '의'
                or self.morph.has_MM(ej)  # 관형사
                or self.morph.is_number_counter(ej)  # 수사+의존명사 등 사용자 헬퍼
            )

        # 보어 범위 확장
        s = e = comp_ej

        # 왼쪽 명사 흡수
        k = comp_ej - 1
        while k >= 1 and k in nodes and _is_np_continuation(k):
            s = k
            k -= 1

        # 오른쪽 확장(pred 직전까지)
        k = comp_ej + 1
        while k < pred and k in nodes and _is_np_continuation(k):
            e = k
            k += 1

        label = SpanLabels.COMP_SUB if is_sub else SpanLabels.COMP
        self.spans.append((label, s - 1, e - 1))

    def _extract_adverbial(self, nodes: Set[int], suffix: str):
        """부사구 추출"""
        for i in sorted(nodes):
            rel = self.graph.get_rel(i)
            is_adv = rel in {"advmod", "obl", "obl:to", "iobj"} or (
                rel in {"nmod", "obj"} and self.morph.has_JKB(i)
            )

            if not is_adv:
                continue

            advp_nodes = self._grow_np(i, nodes)
            if advp_nodes:
                s, e = min(advp_nodes) - 1, max(advp_nodes) - 1
                self.spans.append((SpanLabels.ADVP + suffix, s, e))

    def _extract_adjectival(self):
        """형용사구/관형절 추출 - dependency 무시, 패턴 기반"""
        done = set()

        # 모든 명사 위치 기록
        noun_positions = []
        for i in range(1, self.N + 1):
            if any(t.startswith("NN") for t in self.morph.get_tags(i)):
                noun_positions.append(i)

        for i in range(1, self.N + 1):
            if not self.morph.has_ETM(i) or self.morph.is_topic(i):
                continue

            # Root는 관형절이 될 수 없음
            if self.graph.get_head(i) == 0:
                continue

            # 오른쪽 가장 가까운 명사 찾기
            target = None
            for j in range(i + 1, self.N + 1):
                if any(t.startswith("NN") for t in self.morph.get_tags(j)):
                    target = j
                    break

            if not target:
                continue

            # ===의존명사는 제외===
            # target_tags = self.morph.get_tags(target)
            # if any(t.startswith("NNB") for t in target_tags):
            #    continue
            if not (self.morph.has_ETM(i) or self.morph.has_ADN(i)):
                continue

            # 2) 토픽(JX)은 제외하고 싶으면 별도로 처리
            if self.morph.is_topic(i):
                continue
            # 시작점: 이전 명사 다음
            start = 1

            my_nodes = None
            for root in self.clause_ext.clause_roots:
                nodes = self.clause_ext.clause_nodes.get(root, set())
                if i in nodes:
                    my_nodes = nodes
                    break

            if my_nodes:
                start = min(my_nodes)
            else:
                start = i  # fallback

            # 3) 쉼표 차단 등 기존 로직 유지
            for k in range(start, i):
                if self.graph.get_rel(k) == "punct":
                    start = k + 1

            s = start - 1
            e = i - 1

            if (s, e) not in done:
                self.spans.append((SpanLabels.AP, s, e))

    def _extract_topic(self):
        """토픽 추출"""
        for i in range(1, self.N + 1):
            if self.graph.get_rel(i) == "punct":
                continue
            if self.morph.is_topic(i):
                self.spans.append((SpanLabels.TOPIC, i - 1, i - 1))

    def _deduplicate(self) -> List[Tuple[str, int, int]]:
        """중복 제거"""
        # 직접인용 우선
        print(f"\n=== _deduplicate 시작 ===")
        print(f"spans 개수: {len(self.spans)}")
        has_direct = any(lab == SpanLabels.DIRECT_Q for lab, _, _ in self.spans)
        print(f"has_direct = {has_direct}")

        if has_direct:
            before = len(self.spans)
            self.spans = [
                (lab, s, e) for lab, s, e in self.spans if lab != SpanLabels.INDIRECT_Q
            ]
            after = len(self.spans)
            print(f"간접인용 제거: {before} → {after}")

        # 인용 있으면 절 바 제거
        has_quote = any(
            lab in {SpanLabels.DIRECT_Q, SpanLabels.INDIRECT_Q}
            for lab, _, _ in self.spans
        )
        if has_quote:
            self.spans = [
                (lab, s, e)
                for lab, s, e in self.spans
                if lab not in {SpanLabels.SENT, SpanLabels.MAIN, SpanLabels.SUB}
            ]

        # Main Clause 있으면 Sentence 제거
        has_main = any(lab == SpanLabels.MAIN for lab, _, _ in self.spans)
        if has_main:
            self.spans = [
                (lab, s, e) for lab, s, e in self.spans if lab != SpanLabels.SENT
            ]

        # 중복/포함 제거
        sorted_spans = sorted(self.spans, key=lambda x: (x[1], -(x[2] - x[1])))
        result = []

        for lab, s, e in sorted_spans:
            # 완전 중복
            if any(lab == L and s == S and e == E for L, S, E in result):
                continue
            # 포함 관계
            if any(
                lab == L and s >= S and e <= E and (s, e) != (S, E)
                for L, S, E in result
            ):
                continue
            result.append((lab, s, e))

        return result


# ============================================================================
# 어절추출
# ============================================================================


def extract_spans_eojeol_ej(
    words_ej,
    heads_ej,
    rels_ej,
    groups,
    xpos,
    include_subordinate_obj=True,
    tokens=None,
    morph_char_spans=None,
    raw_text=None,
):

    extractor = KoreanSpanExtractor(
        words_ej,
        heads_ej,
        rels_ej,
        groups,
        xpos,
        tokens,
        morph_char_spans,
        raw_text,
        include_subordinate_obj,
    )
    return extractor.extract


# 형태소 단위 파싱을 어절 단위(=한국어 표기 단위) 의존구조로 재매핑
# [(한국에, head=갔다, rel=obl), (같이, head=갔다, rel=advmod), (여행을, head=갔다, rel=obj), (갔다, head=0, rel=root), (., head=갔다, rel=punct)]
def collapse_to_eojeol_arcs_obj(tokens, arcs, rels, groups, xpos):
    """
    tokens, arcs, rels: 형태소 단위 (M)
    groups: 어절 단위 정보
    xpos: 형태소 품사 정보
    """
    M, E = len(tokens), len(groups)

    # 1. 형태소 -> 어절 매핑
    morph2ej = [0] * M
    for ej_id, g in enumerate(groups, 1):
        for i in range(g["morph_start"], g["morph_end"]):
            morph2ej[i] = ej_id

    # 2. 대표 형태소 선택 기준 함수
    def _tag_rank(tag: str):
        if tag.startswith(
            (
                "NN",
                "NP",
                "NR",
                "VV",
                "VA",
                "VX",
                "VCP",
                "VCN",
                "MM",
                "MAG",
                "MAJ",
                "IC",
                "XR",
                "SN",
                "SL",
                "SH",
            )
        ):
            return 0
        if tag.startswith(("EP", "ET", "XSV", "XSA", "XSN")):
            return 1
        return 2 if tag.startswith(("J", "E", "S")) else 3

    # 3. 각 어절별 후보 형태소 수집
    from collections import defaultdict

    cand = defaultdict(list)
    for i in range(1, M + 1):
        ej_i = morph2ej[i - 1]
        if ej_i == 0:
            continue
        h, rel = arcs[i - 1], rels[i - 1]
        if h == 0:
            cand[ej_i].append(((-1, 0, i), i))
            continue
        ej_h = morph2ej[h - 1]
        if ej_h != ej_i:
            rank = (
                _tag_rank(xpos[i - 1]),
                1 if rel in {"case", "mark", "punct"} else 0,
                i,
            )
            cand[ej_i].append((rank, i))

    # 4. Object Phrase 처리
    heads_ej, rels_ej = [0] * E, ["root"] * E
    for ej_i in range(1, E + 1):
        if not cand.get(ej_i):
            continue
        best_rank, best_morph_idx = sorted(cand[ej_i], key=lambda x: x[0])[0]
        h, rel = arcs[best_morph_idx - 1], rels[best_morph_idx - 1]
        heads_ej[ej_i - 1] = 0 if h == 0 else morph2ej[h - 1]
        rels_ej[ej_i - 1] = rel

    return [g["surface"] for g in groups], heads_ej, rels_ej


PHRASES = {
    "Topic Phrase",
    "Subject Phrase",
    "Subject Phrase (Subordinate)",
    "Object Phrase",
    "Object Phrase (Subordinate)",
    "Verb Phrase",
    "Verb Phrase (Subordinate)",
    "Adverbial Phrase",
    "Adverbial Phrase (Subordinate)",
    "Adjectival Phrase",
    "Noun Phrase",
    "Complement Phrase",
    "Complement Phrase (Subordinate)",
}
CLAUSES = {
    "Subordinate Clause",
    "Main Clause",
    "Sentence",
    "Direct Quotation",
    "Indirect Quotation",
}


def _pack_levels(items):
    levels = []
    for label, s, e in items:
        for level in levels:
            if not any(max(s, S) <= min(e, E) for _, S, E in level):
                level.append((label, s, e))
                break
        else:
            levels.append([(label, s, e)])
    return levels


################################
# 8) HTML Rendering (다크모드 가독성)
################################
def render_phrase_bars(
    words,
    spans,
    groups,
    gloss=None,
    pos_tags=None,
    show_eojeol=True,
    show_pos=True,
    theme: str = "dark",
    density: str = "cozy",
    scale: float = 1.2,
):
    N = len(words)

    phrases = [t for t in spans if t[0] in PHRASES]
    clauses = [t for t in spans if t[0] in CLAUSES]
    span_len = lambda t: (t[2] - t[1])  # 필요시 +1

    phrases.sort(key=lambda x: (span_len(x), x[1], x[0]))  # 길이 ↑, 시작칸 ↑, 라벨명
    clauses.sort(key=lambda x: (span_len(x), x[1], x[0]))

    # 2) 레벨링: phrase 먼저, clause 나중
    levels = _pack_levels(phrases) + _pack_levels(clauses)

    palette = {
        "Topic Phrase": "#f97316",  # orange-500
        "Subordinate Clause": "#60a5fa",  # sky-400
        "Main Clause": "#22c55e",  # green-500
        "Sentence": "#22c55e",  # green-500    pink-500 (#ec4899) #f43f5e (rose-500) #eab308 (yellow-500)
        "Subject Phrase": "#f59e0b",  # amber-500
        "Subject Phrase (Subordinate)": "#f59e0b",
        "Verb Phrase": "#ef4444",  # red-500
        "Verb Phrase (Subordinate)": "#ef4444",
        "Object Phrase": "#a78bfa",  # violet-400
        "Object Phrase (Subordinate)": "#a78bfa",  # violet-400
        "Adverbial Phrase": "#38bdf8",
        "Adverbial Phrase (Subordinate)": "#38bdf8",
        "Adjectival Phrase": "#84cc16",
        "Noun Phrase": "#14b8a6",  # teal-500
        "Complement Phrase": "#6366f1",
        "Complement Phrase (Subordinate)": "#6366f1",
        "Indirect Quotation": "#fb7185",  # rose-400
        "Direct Quotation": "#f472b6",  # pink-400
    }

    def color_for(label: str) -> str:
        return palette.get(label, "#94a3b8")  # default: slate-400

    # 바(구/절) 행 만들기
    bar_rows_html = ""
    for level in levels:
        row = ["<div class='cell'></div>"] * N
        for label, s, e in level:
            row[s] = (
                f"<div class='cell' style='grid-column:{s+1}/{e+2}'>"
                f"  <div class='bar' style='background:{color_for(label)}'>"
                f"    {label}"
                f"  </div>"
                f"</div>"
            )
        bar_rows_html += f"<div class='grid bars'>{''.join(row)}</div>"

    # 4) 토큰 행
    import html as _html, re

    re_punct = re.compile(r"^[^\w\s]+$")
    tok_cells = []
    for i, w in enumerate(words):
        g = gloss[i] if (gloss and gloss[i] is not None) else ""
        if (not g) and re_punct.match(w):
            g = w
        if g == "":
            g = "\u200b"
        p = pos_tags[i] if (show_pos and pos_tags) else ""
        pos_html = f"<div class='tok-pos'>{_html.escape(p)}</div>" if p else ""
        tok_cells.append(
            "<div class='cell tokcell'>"
            "  <div class='token'>"
            f"    <div class='tok-surf'>{_html.escape(w)}</div>"
            f"    <div class='tok-gloss'>{_html.escape(g)}</div>"
            f"    {pos_html}"
            "  </div>"
            "</div>"
        )
    tok_row_html = "".join(tok_cells)

    # 5) 어절칩
    ej_row = render_eojeol_row(groups, N) if groups else ""

    # 6) 최소 CSS + 마크업
    html = f"""
    <style>
      .container {{ background:#0e1116; color:#e8eaed; border-radius:12px; padding:16px; }}
    .grid {{ display:grid; grid-template-columns:repeat({N}, minmax(0,1fr)); gap:8px; }}
    .grid.bars {{ grid-auto-rows:28px; margin-top:14px; }}
    .cell {{ min-width:0; }}

    .ejchip {{ background:#1f2735; border:1px solid #2a3550; border-radius:8px; padding:8px 10px;
            text-align:center; font-weight:700; }}
    .token {{ display:flex; flex-direction:column; align-items:center; gap:4px; }}
    .tok-surf {{ font-size:14px; }}
    .tok-gloss {{ font-size:12px; text-transform:uppercase; }}
    .tok-pos {{ font-size:11px; }}

    .bar {{ height:100%; border-radius:999px; display:flex; align-items:center; justify-content:center;
            font-size:12px; font-weight:600; color:#fff; background:var(--bar-color,#2f3b58);
            border:none; box-shadow:none; filter:none; }}

    .tok-surf, .tok-gloss, .tok-pos, .bar {{-webkit-font-smoothing:antialiased; -moz-osx-font-smoothing:grayscale; text-rendering:optimizeLegibility;}}
    </style>
    <div class="container">
      <div class="grid ej">{ej_row}</div>
      <div class="grid tokens">{tok_row_html}</div>
      {bar_rows_html}
    </div>
    """
    return html


############################
# 8) Streamlit UI
############################
# ========================= 7) Glossing Pipeline =========================
client = load_openai_client()

st.write("🔑 OpenAI client loaded:", client is not None)


def kiwi_token_spans_for_gloss(kiwi: Kiwi, sentence: str):
    ts = kiwi.tokenize(sentence)
    g_tokens = [t.form for t in ts]
    g_spans = [(t.start, t.start + t.len) for t in ts]
    return g_tokens, g_spans


@st.cache_resource(show_spinner=True)
def load_models_for_gloss(
    pos_model_path,
    pos_tok_path,
    le_path,
    ce_model_path,
    ce_tok_path,
    pos_device: str,
    ce_device: str,
):

    pos_tok, pos_model, label_encoder = load_pos_model(
        pos_model_path, pos_tok_path, le_path
    )
    ce_tok, ce_model = load_ce_model(ce_model_path, ce_tok_path)
    pos_model.to(torch.device(pos_device)).eval()
    ce_model.to(torch.device(ce_device)).eval()

    return kiwi, pos_tok, pos_model, label_encoder, ce_tok, ce_model


PUNC_TAGS = {"SF", "SP", "SS", "SE", "SO", "SW", "SY"}


def rule_gloss(form: str, pos: str) -> Optional[Tuple[str, str]]:
    if pos.split("+")[0] in PUNC_TAGS or re.fullmatch(r"[^\w\s]+", form):
        return form, "punct_self"

    g = RULE_FORM_POS.get((form, pos))
    if g is not None:
        return (g if isinstance(g, str) else g[0]), "rule_form_pos"
    rules = RULE_REGEX_POS.get(pos)
    if rules:
        for pat, gloss in rules:
            if pat.fullmatch(form) or pat.search(form):
                return gloss, "rule_regex_pos"
    return None


def compound_rule_with_context(tokens, pos_tags, i):
    for key in sorted(COMPOUND_JKB_TO.keys(), key=lambda k: len(k), reverse=True):
        n = len(key) // 2
        if i + n > len(tokens):
            continue
        ok = True
        for k in range(n):
            f_exp, p_exp = key[2 * k], key[2 * k + 1]
            f_act, p_act = tokens[i + k], pos_tags[i + k]
            if f_exp != ANY and f_exp != f_act:
                ok = False
                break
            if p_exp != ANY and p_exp != p_act:
                ok = False
                break
        if ok:
            return COMPOUND_JKB_TO[key], n, "compound_ngram"
    return None


@torch.no_grad()
def bert_pos(tokens: List[str], pos_tok, pos_model, label_encoder) -> List[str]:
    if pos_model is None:
        return ["NA"] * len(tokens)
    enc = pos_tok(
        tokens,
        is_split_into_words=True,
        return_tensors="pt",
        truncation=True,
        max_length=128,
        padding="max_length",
    )
    enc = {k: v.to(device_pos) for k, v in enc.items()}
    logits = pos_model(**enc).logits
    preds = logits.argmax(-1)[0].cpu().numpy()
    tags = label_encoder.inverse_transform(preds[: len(tokens)])
    return tags.tolist()


def build_pair_for_gloss(
    sentence: str,
    tokens: List[str],
    idx: int,
    lemma: str,
    pos_kor: str,
    candidate: str,
    win=40,
):
    l = max(0, idx - win)
    r = min(len(tokens), idx + win + 1)
    marked = tokens[l:r].copy()
    marked[idx - l] = f"[TGT]{tokens[idx]}[/TGT]"
    text_a = " ".join(marked)
    text_b = f"lemma={lemma}; pos={pos_kor}; gloss={candidate}"
    return text_a, text_b


@torch.no_grad()
def score_candidates_ce(
    sentence: str,
    tokens: List[str],
    idx: int,
    lemma: str,
    pos_kor: str,
    candidates: List[str],
    ce_tok,
    ce_model,
) -> List[float]:
    if ce_model is None or not candidates:
        return [1.0 / len(candidates)] * len(candidates) if candidates else []
    pairs = [
        build_pair_for_gloss(sentence, tokens, idx, lemma, pos_kor, c)
        for c in candidates
    ]
    enc = ce_tok(
        [a for a, _ in pairs],
        [b for _, b in pairs],
        padding=True,
        truncation=True,
        max_length=320,
        return_tensors="pt",
    ).to(device_ce)
    logits = ce_model(**enc).logits.squeeze(-1)
    return logits.detach().cpu().tolist()


def select_best_gloss_ce(
    sentence: str,
    tokens: List[str],
    idx: int,
    lemma: str,
    pos_kor: str,
    candidates: List[str],
    tau: float,
    margin: float,
    ce_tok=None,
    ce_model=None,
):
    if not candidates:
        return None, {"rule": "no_candidates"}
    scores = score_candidates_ce(
        sentence, tokens, idx, lemma, pos_kor, candidates, ce_tok, ce_model
    )
    soft = torch.softmax(torch.tensor(scores), dim=0).numpy().tolist()
    top1_idx = int(np.argmax(soft))
    top1_p = float(soft[top1_idx])
    meta_common = {
        "candidates": candidates,
        "probs": [float(p) for p in soft],
        "top1_idx": top1_idx,
        "tau": tau,
        "margin": margin,
    }
    if tau > 0.0 and top1_p < tau:
        m = {"rule": "reject_tau", "top1": top1_p}
        m.update(meta_common)
        return None, m
    if margin > 0.0 and len(candidates) > 1:
        srt = sorted(soft, reverse=True)
        if (srt[0] - srt[1]) < margin:
            m = {"rule": "reject_margin", "top1": float(srt[0]), "top2": float(srt[1])}
            m.update(meta_common)
            return None, m
    m = {"rule": "ce", "top1": top1_p}
    m.update(meta_common)
    return candidates[top1_idx], m


def _safe_json_extract(s: str):
    if not s:
        return None
    try:
        m = re.search(r"\{.*\}", s, re.DOTALL)
        if m:
            return json.loads(m.group(0))
        return json.loads(s)
    except Exception:
        m_idx = re.search(r"\"index\"\s*:\s*(\d+)", s)
        if m_idx:
            return {"index": int(m_idx.group(1))}
        m_gloss = re.search(r"\"gloss\"\s*:\s*\"([A-Za-z0-9\-\s]+)\"", s)
        if m_gloss:
            return {"gloss": m_gloss.group(1).strip()}
    return None


def openai_call(prompt: str) -> str:
    resp = client.responses.create(
        model="gpt-4o",
        input=prompt,
        temperature=0.0,
        max_output_tokens=64,
    )
    return (resp.output_text or "").strip()


llm_fn = openai_call


def openai_pick_from_candidates(
    form, lemma, pos_kor, pos_eng, candidates, sentence, _llm_fn
) -> str:
    gloss_list = "\n".join(f"{i+1}. {g}" for i, g in enumerate(candidates))
    sent_marked = sentence.replace(form, f"[TGT]{form}[/TGT]", 1)
    prompt = (
        "You are a bilingual lexicographer conforming to strict output rules.\n"
        "\n"
        "[TASK]\n"
        "Pick the MOST LITERAL English gloss (dictionary lemma sense) for the TARGET token.\n"
        "Avoid idioms, paraphrases, inflected forms, or multiword expressions unless the base sense itself is multiword.\n"
        "\n"
        "[INPUT]\n"
        f"Sentence: {sent_marked}\n"
        f"Surface: {form}\n"
        f"Lemma: {lemma}\n"
        f"POS: {pos_eng} ({pos_kor})\n"
        "Candidates:\n"
        f"{gloss_list}\n"
        "\n"
        "[DECISION RULES]\n"
        "1) Prioritize the dictionary base meaning of the lemma.\n"
        "2) Select the candidate that best fits the SENTENCE context literally (not figuratively).\n"
        "3) If multiple are equally literal, choose the one with:\n"
        "   - (a) part-of-speech compatibility, then\n"
        "   - (b) shortest and most canonical lemma form, then\n"
        "   - (c) earliest index.\n"
        "4) Do NOT invent a new gloss. Choose only from the list.\n"
        "\n"
        "[OUTPUT FORMAT]\n"
        "Return STRICT JSON only, no prose, matching this schema and example.\n"
        'Schema: {"index": <integer 1..N>}\n'
        'Example: {"index": 2}\n'
    )

    out = _llm_fn(prompt)
    obj = _safe_json_extract(out)
    if isinstance(obj, dict) and "index" in obj:
        idx = int(obj["index"]) - 1
        if 0 <= idx < len(candidates):
            return candidates[idx]
    return candidates[0]


def openai_generate_gloss(form, pos_kor, sentence, _llm_fn) -> str:
    pos_hint = (
        "Verb → base form (e.g., 'go'); "
        "Noun → singular base form (e.g., 'book'); "
        "Adjective → positive base form (e.g., 'good')."
    )

    prompt = (
        "You are a bilingual lexicographer. Generate a SINGLE-WORD English gloss.\n"
        "\n"
        "[TASK]\n"
        "Given the sentence and the target word with POS (Korean), output the most suitable, literal English gloss.\n"
        "Do NOT output explanations, examples, or multiple words unless the canonical lemma is hyphenated (e.g., 'so-so').\n"
        "\n"
        "[INPUT]\n"
        f'Sentence: "{sentence}"\n'
        f'Word: "{form}" (POS: {pos_kor})\n'
        "\n"
        "[FORM CONSTRAINTS]\n"
        f"{pos_hint}\n"
        "Lowercase preferred. No punctuation except hyphen when part of lemma.\n"
        "Avoid idioms, phrasal verbs, or paraphrases.\n"
        "\n"
        "[OUTPUT FORMAT]\n"
        "Return STRICT JSON only, no prose.\n"
        'Schema: {"gloss": "<single word>"}\n'
        "Examples:\n"
        '{"gloss": "go"}\n'
        '{ "gloss": "book" }\n'
        '{ "gloss": "good" }\n'
    )

    out = _llm_fn(prompt)
    obj = _safe_json_extract(out)
    if isinstance(obj, dict) and isinstance(obj.get("gloss"), str):
        gloss = re.sub(r"[^A-Za-z0-9\- ]", "", obj["gloss"]).strip().lower()
        return (gloss.split()[0] if " " in gloss else gloss) or "unknown"
    fallback = re.sub(r"[^A-Za-z0-9\- ]", "", (out or "")).strip().lower()
    return fallback.split()[0] if fallback else "unknown"


def gloss_sequence(
    sentence: str,
    gloss_dict: Dict[Tuple[str, str], List[str]],
    tau: float,
    margin: float,
    kiwi_for_gloss: Kiwi,
    pos_tok,
    pos_model,
    label_encoder,
    ce_tok,
    ce_model,
    use_llm: bool,
) -> List[dict]:

    tokens, xpos, spans_off = kiwi_morphs(kiwi_for_gloss, sentence)
    pos_tags = bert_pos(tokens, pos_tok, pos_model, label_encoder)

    outputs = []
    i = 0
    while i < len(tokens):
        form, lemma, pos = tokens[i], lemmas[i], pos_tags[i]
        pos_kor = POS_MAP.get(pos, "NA")
        pos_eng = POS_ENG_MAP.get(pos, "NA")

        hit = compound_rule_with_context(tokens, pos_tags, i)
        if hit is not None:
            gloss, span, meta_rule = hit
            outputs.append(
                {
                    "token": form,
                    "pos": pos,
                    "pos_kor": pos_kor,
                    "pos_eng": pos_eng,
                    "gloss": gloss,
                    "meta": {"rule": meta_rule, "span": span},
                }
            )
            for k in range(1, span):
                j = i + k
                outputs.append(
                    {
                        "token": tokens[j],
                        "pos": pos_tags[j],
                        "pos_kor": POS_MAP.get(pos_tags[j], "NA"),
                        "pos_eng": POS_ENG_MAP.get(pos_tags[j], "NA"),
                        "gloss": "",
                        "meta": {"rule": "compound_tail", "head_index": i},
                    }
                )
            i += span
            continue

        rule = rule_gloss(form, pos)
        if rule is not None:
            gloss, meta_rule = rule
            outputs.append(
                {
                    "token": form,
                    "pos": pos,
                    "pos_kor": pos_kor,
                    "pos_eng": pos_eng,
                    "gloss": gloss,
                    "meta": {"rule": meta_rule},
                }
            )
            i += 1
            continue

        gloss = None
        meta = {"rule": "none"}
        cand = gloss_dict.get((form, pos_kor), [])
        if len(cand) == 1:
            gloss, meta = cand[0], {"rule": "lexicon_form"}
        elif len(cand) > 1:
            gloss, meta = select_best_gloss_ce(
                sentence, tokens, i, lemma, pos_kor, cand, tau, margin, ce_tok, ce_model
            )

        if gloss is None:
            cand2 = gloss_dict.get((lemma, pos_kor), [])
            if len(cand2) == 1:
                gloss, meta = cand2[0], {"rule": "lexicon_lemma"}
            elif len(cand2) > 1:
                gloss, meta = select_best_gloss_ce(
                    sentence,
                    tokens,
                    i,
                    lemma,
                    pos_kor,
                    cand2,
                    tau,
                    margin,
                    ce_tok,
                    ce_model,
                )

        if gloss is None and use_llm and llm_fn:
            pool = cand if cand else (cand2 if "cand2" in locals() else [])
            if pool:
                chosen = openai_pick_from_candidates(
                    form, lemma, pos_kor, pos_eng, pool, sentence, _llm_fn=llm_fn
                )
                gloss = chosen
                try:
                    idx = pool.index(chosen)
                except ValueError:
                    idx = None
                meta = {"rule": "llm_select", "candidates": pool, "top1_idx": idx}
            else:
                gloss = openai_generate_gloss(form, pos_kor, sentence, _llm_fn=llm_fn)
                meta = {"rule": "llm_generate"}

        outputs.append(
            {
                "token": form,
                "pos": pos,
                "pos_kor": pos_kor,
                "pos_eng": pos_eng,
                "gloss": gloss,
                "meta": meta,
            }
        )
        i += 1
    return outputs


# ----- Alignment: gloss tokens → morph tokens by character-span overlap -----
def align_list_to_morph(
    source_list: List,
    source_spans: List[Tuple[int, int]],
    morph_spans: List[Tuple[int, int]],
):
    def ovlp(a, b, c, d):  # [a,b) ∩ [c,d) length
        return max(0, min(b, d) - max(a, c))

    aligned = []
    for ms, me in morph_spans:
        best_j, best_len = 0, -1
        for j, (gs, ge) in enumerate(source_spans):
            L = ovlp(ms, me, gs, ge)
            if L > best_len:
                best_len, best_j = L, j
        aligned.append(
            source_list[best_j]
            if (best_len > 0 and source_list)
            else ("" if source_list else {})
        )
    return aligned


# ====================
def gloss_sequence_from_tokens(
    sentence: str,
    tokens: List[str],
    lemmas: List[str],
    gloss_dict: Dict[Tuple[str, str], List[str]],
    tau: float,
    margin: float,
    pos_tok,
    pos_model,
    label_encoder,
    ce_tok,
    ce_model,
    use_llm: bool,
) -> List[dict]:
    # kiwi_morphs 호출 제거: 바깥에서 만든 tokens/lemmas 사용
    pos_tags = bert_pos(tokens, pos_tok, pos_model, label_encoder)

    outputs = []
    i = 0
    while i < len(tokens):
        form, lemma, pos = tokens[i], lemmas[i], pos_tags[i]
        pos_kor = POS_MAP.get(pos, "NA")
        pos_eng = POS_ENG_MAP.get(pos, "NA")

        # compound
        hit = compound_rule_with_context(tokens, pos_tags, i)
        if hit is not None:
            gloss, span, meta_rule = hit
            outputs.append(
                {
                    "token": form,
                    "lemma": lemma,
                    "pos": pos,
                    "pos_kor": pos_kor,
                    "pos_eng": pos_eng,
                    "gloss": gloss,
                    "meta": {"rule": meta_rule, "span": span},
                }
            )
            for k in range(1, span):
                j = i + k
                outputs.append(
                    {
                        "token": tokens[j],
                        "lemma": lemmas[j],
                        "pos": pos_tags[j],
                        "pos_kor": POS_MAP.get(pos_tags[j], "NA"),
                        "pos_eng": POS_ENG_MAP.get(pos_tags[j], "NA"),
                        "gloss": None,
                        "meta": {"rule": "compound_tail", "head_index": i},
                    }
                )
            i += span
            continue

        # rule
        rule = rule_gloss(form, pos)
        if rule is not None:
            gloss, meta_rule = rule
            outputs.append(
                {
                    "token": form,
                    "lemma": lemma,
                    "pos": pos,
                    "pos_kor": pos_kor,
                    "pos_eng": pos_eng,
                    "gloss": gloss,
                    "meta": {"rule": meta_rule},
                }
            )
            i += 1
            continue

        # lexicon
        gloss, meta = None, {"rule": "none"}
        cand = gloss_dict.get((form, pos_kor), [])
        if len(cand) == 1:
            gloss, meta = cand[0], {"rule": "lexicon_form"}
        elif len(cand) > 1:
            gloss, meta = select_best_gloss_ce(
                sentence, tokens, i, lemma, pos_kor, cand, tau, margin, ce_tok, ce_model
            )

        if gloss is None:
            cand2 = gloss_dict.get((lemma, pos_kor), [])
            if len(cand2) == 1:
                gloss, meta = cand2[0], {"rule": "lexicon_lemma"}
            elif len(cand2) > 1:
                gloss, meta = select_best_gloss_ce(
                    sentence,
                    tokens,
                    i,
                    lemma,
                    pos_kor,
                    cand2,
                    tau,
                    margin,
                    ce_tok,
                    ce_model,
                )

        # LLM fallback
        if gloss is None and use_llm and llm_fn:
            pool = cand if cand else (cand2 if "cand2" in locals() else [])
            if pool:
                chosen = openai_pick_from_candidates(
                    form, lemma, pos_kor, pos_eng, pool, sentence, _llm_fn=llm_fn
                )
                gloss = chosen
                try:
                    idx = pool.index(chosen)
                except ValueError:
                    idx = None
                meta = {"rule": "llm_select", "candidates": pool, "top1_idx": idx}
            else:
                gloss = openai_generate_gloss(form, pos_kor, sentence, _llm_fn=llm_fn)
                meta = {"rule": "llm_generate"}

        outputs.append(
            {
                "token": form,
                "lemma": lemma,
                "pos": pos,
                "pos_kor": pos_kor,
                "pos_eng": pos_eng,
                "gloss": gloss,
                "meta": meta,
            }
        )
        i += 1
    return outputs


parser, kiwi = load_resources()


colL, colR = st.columns([2, 1])

kiwi_gloss, pos_tok, pos_model, label_encoder, ce_tok, ce_model = load_models_for_gloss(
    MODEL_PATH_POS,
    TOKENIZER_PATH_POS,
    LABEL_ENCODER_PATH,
    MODEL_PATH_CE,
    TOKENIZER_PATH_CE,
    str(device_pos),
    str(device_ce),
)
with colL:
    text = st.text_input(
        "문장:",
        '엄마가 나에게 "집에 언제 와?"라고  물었다.',
        placeholder="문장을 입력하세요",
    )
with colR:
    st.write("")

run = st.button("🚀 분석 실행")

if run and text.strip():
    with st.spinner("분석 중..."):
        tokens, xpos, spans_off, lemmas = kiwi_morphs(kiwi, text)
        words_m, upos_m, arcs_m, rels_m = parse_dep(parser, tokens)

        # === SuPar advcl 오류 수정 ===
        for i in range(len(rels_m)):
            if rels_m[i] == "advcl" and i < len(xpos):
                tag = xpos[i].split("+")[0]  # 복합 태그 처리
                # 관형사(MM) 또는 형용사(VA)면 amod로 수정
                if tag in {"MM", "VA"}:
                    rels_m[i] = "amod"

        pos_eng_for_view = [POS_ENG_MAP.get(t.split("+")[0], t) for t in xpos]

        # 2) 어절 그룹핑 + 어절 단위로 의존구조 압축
        groups = group_by_eojeol(text, tokens, spans_off)
        # 어절 단위로 압축
        # st.header("구문분석 화살표로 나타내기")
        words_ej, heads_ej, rels_ej = collapse_to_eojeol_arcs_obj(
            tokens, arcs_m, rels_m, groups, xpos
        )

        print(list(zip(range(len(words_ej)), words_ej, rels_ej, heads_ej)))

        # ✅ 루트-서브트리 기반 어절 스팬 추출 (주절/종속절, S/O, VP)
        spans_ej = extract_spans_eojeol_ej(
            words_ej,
            heads_ej,
            rels_ej,
            groups,
            xpos,
            include_subordinate_obj=True,
            tokens=tokens,
            morph_char_spans=spans_off,
            raw_text=text,
        )
        # 이 부분의 출력을 보내주세요
        for lab, a, b in spans_ej():
            print("먼지볼래?", lab, [a, b], "::", " ".join(words_ej[a : b + 1]))
        # 4) 어절 스팬 → 형태소 인덱스 스팬
        spans_m = map_eojeol_spans_to_morph(spans_ej(), groups)

        # --- (B) Glossing ---
        # outs = gloss_sequence(text, gloss_dict, TAU, MARGIN,
        #                      kiwi_gloss, pos_tok, pos_model, label_encoder, ce_tok, ce_model,
        #                      use_llm=USE_LLM and (client is not None))

        outs = gloss_sequence_from_tokens(
            sentence=text,
            tokens=tokens,  # 위에서 만든 것 재사용
            lemmas=lemmas,  # kiwi_morphs 확장으로 얻거나, 없으면 form 기반으로 만들어 전달
            gloss_dict=gloss_dict,
            tau=TAU,
            margin=MARGIN,
            pos_tok=pos_tok,
            pos_model=pos_model,
            label_encoder=label_encoder,
            ce_tok=ce_tok,
            ce_model=ce_model,
            use_llm=USE_LLM,
        )

        gloss_texts = [(o.get("gloss") or "") for o in outs]
        metas_list = [o.get("meta", {}) for o in outs]

        gloss_for_morph = gloss_texts
        metas_for_morph = metas_list

        phrase_html = render_phrase_bars(
            tokens,
            spans_m,
            groups,
            gloss=gloss_for_morph,
            pos_tags=pos_eng_for_view,
            show_eojeol=True,
            theme="dark",
            density="cozy",
            scale=1.2,
        )

        # st.markdown(phrase_html, unsafe_allow_html=True)
        st.components.v1.html(phrase_html, height=680, scrolling=True)
        # 디버깅 출력(권장)
        print(list(zip(range(len(words_ej)), words_ej, rels_ej, heads_ej)))
        for lab, a, b in spans_ej():

            print(lab, [a, b], "::", " ".join(words_ej[a : b + 1]))
