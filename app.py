from pathlib import Path
import html
import warnings

import joblib
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore", category=UserWarning)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "xgb_model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"
ENCODERS_PATH = BASE_DIR / "encoders.pkl"
DATA_PATH = BASE_DIR / "mushrooms.csv"

st.set_page_config(
    page_title="Mushroom Insight | تصنيف الفطر",
    page_icon="🍄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Arabic labels and explanations are based on the UCI Mushroom dataset documentation.
# Each displayed Arabic choice maps back to the original one-letter dataset code.
FEATURES = {
    "cap-shape": {
        "title": "شكل القبعة",
        "group": "القبعة",
        "description": "الشكل الخارجي لقبعة الفطر.",
        "values": {
            "b": ("جرسية", "Bell-shaped", "تشبه شكل الجرس."),
            "c": ("مخروطية", "Conical", "تأخذ شكلًا مخروطيًا."),
            "x": ("محدبة", "Convex", "منحنية للخارج مثل القبة."),
            "f": ("مسطحة", "Flat", "سطحها مسطح أو شبه مستوٍ."),
            "k": ("ذات نتوء", "Knobbed", "يوجد بروز أو نتوء في منتصف القبعة."),
            "s": ("غائرة", "Sunken", "يوجد انخفاض في منتصف القبعة."),
        },
    },
    "cap-surface": {
        "title": "سطح القبعة",
        "group": "القبعة",
        "description": "ملمس السطح الخارجي لقبعة الفطر.",
        "values": {
            "f": ("ليفية", "Fibrous", "تظهر عليها ألياف أو خيوط دقيقة."),
            "g": ("ذات أخاديد", "Grooves", "توجد بها أخاديد أو خطوط غائرة."),
            "y": ("حرشفية", "Scaly", "تبدو مغطاة بحراشف أو قشيرات."),
            "s": ("ملساء", "Smooth", "سطحها ناعم دون بروزات واضحة."),
        },
    },
    "cap-color": {
        "title": "لون القبعة",
        "group": "القبعة",
        "description": "اللون المسجل لقبعة الفطر في مجموعة البيانات.",
        "values": {
            "n": ("بني", "Brown", "درجة من درجات اللون البني."),
            "b": ("بيج فاتح", "Buff", "لون بيج أو كريمي فاتح."),
            "c": ("قرفي", "Cinnamon", "لون بني دافئ يشبه لون القرفة."),
            "g": ("رمادي", "Gray", "درجة من درجات اللون الرمادي."),
            "r": ("أخضر", "Green", "درجة من درجات اللون الأخضر."),
            "p": ("وردي", "Pink", "درجة من درجات اللون الوردي."),
            "u": ("أرجواني", "Purple", "درجة من درجات اللون الأرجواني."),
            "e": ("أحمر", "Red", "درجة من درجات اللون الأحمر."),
            "w": ("أبيض", "White", "درجة من درجات اللون الأبيض."),
            "y": ("أصفر", "Yellow", "درجة من درجات اللون الأصفر."),
        },
    },
    "bruises": {
        "title": "ظهور كدمات عند اللمس",
        "group": "القبعة",
        "description": "هل تظهر على الفطر علامات كدمات أو تغير لون عند تعرضه للضغط؟",
        "values": {
            "t": ("تظهر كدمات", "Bruises", "تظهر علامات كدمات أو تغير لون."),
            "f": ("لا تظهر كدمات", "No bruises", "لا تُسجل كدمات في العينة."),
        },
    },
    "odor": {
        "title": "الرائحة",
        "group": "خصائص أخرى",
        "description": "وصف الرائحة المسجلة لعينة الفطر.",
        "values": {
            "a": ("رائحة اللوز", "Almond", "رائحة تشبه اللوز."),
            "l": ("رائحة اليانسون", "Anise", "رائحة تشبه اليانسون."),
            "c": ("رائحة الكريوزوت", "Creosote", "رائحة كريوزوت مميزة."),
            "y": ("رائحة سمكية", "Fishy", "رائحة تشبه رائحة السمك."),
            "f": ("رائحة كريهة", "Foul", "رائحة كريهة أو منفّرة."),
            "m": ("رائحة عفنة/ترابية", "Musty", "رائحة مكتومة تشبه العفن أو التراب الرطب."),
            "n": ("بلا رائحة ملحوظة", "None", "لا توجد رائحة ملحوظة في وصف العينة."),
            "p": ("رائحة نفاذة", "Pungent", "رائحة قوية وحادة."),
            "s": ("رائحة توابل", "Spicy", "رائحة تشبه التوابل."),
        },
    },
    "gill-attachment": {
        "title": "اتصال الصفائح بالساق",
        "group": "الصفائح أسفل القبعة",
        "description": "طريقة اتصال الصفائح الموجودة أسفل القبعة بساق الفطر.",
        "values": {
            "a": ("متصلة بالساق", "Attached", "الصفائح متصلة بالساق."),
            "f": ("حرة", "Free", "الصفائح لا تتصل مباشرة بالساق."),
            "d": ("منحدرة على الساق", "Descending", "الصفائح تمتد إلى أسفل على طول الساق."),
            "n": ("ذات اتصال مقعّر", "Notched", "توجد فجوة أو تقعر عند موضع اتصال الصفائح بالساق."),
        },
    },
    "gill-spacing": {
        "title": "المسافة بين الصفائح",
        "group": "الصفائح أسفل القبعة",
        "description": "مدى تقارب أو تباعد الصفائح الموجودة أسفل القبعة.",
        "values": {
            "c": ("متقاربة", "Close", "المسافات بين الصفائح صغيرة."),
            "w": ("مزدحمة", "Crowded", "الصفائح كثيرة ومتقاربة جدًا."),
            "d": ("متباعدة", "Distant", "توجد مسافات واضحة بين الصفائح."),
        },
    },
    "gill-size": {
        "title": "حجم الصفائح",
        "group": "الصفائح أسفل القبعة",
        "description": "الحجم أو العرض النسبي للصفائح.",
        "values": {
            "b": ("عريضة", "Broad", "الصفائح عريضة نسبيًا."),
            "n": ("ضيقة", "Narrow", "الصفائح ضيقة نسبيًا."),
        },
    },
    "gill-color": {
        "title": "لون الصفائح",
        "group": "الصفائح أسفل القبعة",
        "description": "اللون المسجل للصفائح الموجودة أسفل القبعة.",
        "values": {
            "k": ("أسود", "Black", "لون أسود."),
            "n": ("بني", "Brown", "لون بني."),
            "b": ("بيج فاتح", "Buff", "لون بيج أو كريمي فاتح."),
            "h": ("شوكولاتي", "Chocolate", "لون بني داكن يشبه الشوكولاتة."),
            "g": ("رمادي", "Gray", "لون رمادي."),
            "r": ("أخضر", "Green", "لون أخضر."),
            "o": ("برتقالي", "Orange", "لون برتقالي."),
            "p": ("وردي", "Pink", "لون وردي."),
            "u": ("أرجواني", "Purple", "لون أرجواني."),
            "e": ("أحمر", "Red", "لون أحمر."),
            "w": ("أبيض", "White", "لون أبيض."),
            "y": ("أصفر", "Yellow", "لون أصفر."),
        },
    },
    "stalk-shape": {
        "title": "شكل الساق",
        "group": "الساق",
        "description": "الشكل العام لساق الفطر.",
        "values": {
            "e": ("تزداد سُمكًا", "Enlarging", "يصبح شكل الساق أكثر اتساعًا في أحد طرفيها."),
            "t": ("تتناقص سُمكًا", "Tapering", "تضيق الساق تدريجيًا باتجاه أحد طرفيها."),
        },
    },
    "stalk-root": {
        "title": "شكل قاعدة الساق / الجذر",
        "group": "الساق",
        "description": "وصف شكل الجزء السفلي من الساق. قد تكون المعلومة غير متاحة في بعض السجلات.",
        "values": {
            "b": ("بصلية", "Bulbous", "قاعدة منتفخة تشبه شكل البصلة."),
            "c": ("هراوية", "Club", "قاعدة أعرض أو منتفخة مثل الهراوة."),
            "u": ("كأسية", "Cup", "قاعدة تشبه الكأس."),
            "e": ("متساوية السُمك", "Equal", "الساق متقاربة السُمك على امتدادها."),
            "z": ("ذات خيوط جذرية", "Rhizomorphs", "تظهر خيوط أو تراكيب جذرية دقيقة."),
            "r": ("متجذرة", "Rooted", "لها امتداد جذري واضح."),
            "?": ("غير محددة في السجل", "Missing", "مجموعة البيانات لا تحتوي على وصف لهذه الخاصية في هذا السجل."),
        },
    },
    "stalk-surface-above-ring": {
        "title": "ملمس الساق أعلى الحلقة",
        "group": "الساق",
        "description": "ملمس سطح الساق في الجزء الواقع أعلى الحلقة.",
        "values": {
            "f": ("ليفية", "Fibrous", "سطح ذو ألياف دقيقة."),
            "y": ("حرشفية", "Scaly", "سطح تظهر عليه حراشف أو قشيرات."),
            "k": ("حريرية", "Silky", "سطح ذو ملمس أو مظهر حريري."),
            "s": ("ملساء", "Smooth", "سطح ناعم."),
        },
    },
    "stalk-surface-below-ring": {
        "title": "ملمس الساق أسفل الحلقة",
        "group": "الساق",
        "description": "ملمس سطح الساق في الجزء الواقع أسفل الحلقة.",
        "values": {
            "f": ("ليفية", "Fibrous", "سطح ذو ألياف دقيقة."),
            "y": ("حرشفية", "Scaly", "سطح تظهر عليه حراشف أو قشيرات."),
            "k": ("حريرية", "Silky", "سطح ذو ملمس أو مظهر حريري."),
            "s": ("ملساء", "Smooth", "سطح ناعم."),
        },
    },
    "stalk-color-above-ring": {
        "title": "لون الساق أعلى الحلقة",
        "group": "الساق",
        "description": "لون الجزء من الساق الواقع أعلى الحلقة.",
        "values": {
            "n": ("بني", "Brown", "لون بني."), "b": ("بيج فاتح", "Buff", "لون بيج أو كريمي فاتح."),
            "c": ("قرفي", "Cinnamon", "لون يشبه القرفة."), "g": ("رمادي", "Gray", "لون رمادي."),
            "o": ("برتقالي", "Orange", "لون برتقالي."), "p": ("وردي", "Pink", "لون وردي."),
            "e": ("أحمر", "Red", "لون أحمر."), "w": ("أبيض", "White", "لون أبيض."),
            "y": ("أصفر", "Yellow", "لون أصفر."),
        },
    },
    "stalk-color-below-ring": {
        "title": "لون الساق أسفل الحلقة",
        "group": "الساق",
        "description": "لون الجزء من الساق الواقع أسفل الحلقة.",
        "values": {
            "n": ("بني", "Brown", "لون بني."), "b": ("بيج فاتح", "Buff", "لون بيج أو كريمي فاتح."),
            "c": ("قرفي", "Cinnamon", "لون يشبه القرفة."), "g": ("رمادي", "Gray", "لون رمادي."),
            "o": ("برتقالي", "Orange", "لون برتقالي."), "p": ("وردي", "Pink", "لون وردي."),
            "e": ("أحمر", "Red", "لون أحمر."), "w": ("أبيض", "White", "لون أبيض."),
            "y": ("أصفر", "Yellow", "لون أصفر."),
        },
    },
    "veil-type": {
        "title": "نوع الغشاء",
        "group": "الغشاء والحلقة",
        "description": "نوع الغشاء الرقيق المرتبط بجسم الفطر.",
        "values": {
            "p": ("جزئي", "Partial", "غشاء جزئي يغطي الصفائح في مرحلة من مراحل النمو."),
            "u": ("كلي", "Universal", "غشاء كلي يحيط بجسم الفطر في مرحلة مبكرة."),
        },
    },
    "veil-color": {
        "title": "لون الغشاء",
        "group": "الغشاء والحلقة",
        "description": "اللون المسجل للغشاء.",
        "values": {
            "n": ("بني", "Brown", "لون بني."), "o": ("برتقالي", "Orange", "لون برتقالي."),
            "w": ("أبيض", "White", "لون أبيض."), "y": ("أصفر", "Yellow", "لون أصفر."),
        },
    },
    "ring-number": {
        "title": "عدد الحلقات",
        "group": "الغشاء والحلقة",
        "description": "عدد الحلقات الظاهرة على ساق الفطر.",
        "values": {
            "n": ("لا توجد حلقة", "None", "لا توجد حلقة مسجلة."),
            "o": ("حلقة واحدة", "One", "توجد حلقة واحدة."),
            "t": ("حلقتان", "Two", "توجد حلقتان."),
        },
    },
    "ring-type": {
        "title": "نوع الحلقة",
        "group": "الغشاء والحلقة",
        "description": "وصف شكل الحلقة أو طبيعتها حول الساق.",
        "values": {
            "c": ("نسيج يشبه شبكة العنكبوت", "Cobwebby", "حلقة أو بقايا غشائية خيطية تشبه شبكة العنكبوت."),
            "e": ("سريعة الزوال", "Evanescent", "حلقة مؤقتة قد تختفي مع نمو الفطر."),
            "f": ("متسعة للخارج", "Flaring", "حلقة تتسع أو تنفتح إلى الخارج."),
            "l": ("كبيرة", "Large", "حلقة كبيرة الحجم."),
            "n": ("لا توجد حلقة", "None", "لا توجد حلقة مسجلة."),
            "p": ("متدلية", "Pendant", "حلقة متدلية حول الساق."),
            "s": ("غمدية", "Sheathing", "حلقة أو غلاف يحيط بالساق."),
            "z": ("محددة بنطاق", "Zone", "حلقة أو نطاق محدد حول الساق."),
        },
    },
    "spore-print-color": {
        "title": "لون طبعة الأبواغ",
        "group": "الأبواغ والبيئة",
        "description": "لون الأثر الذي تتركه الأبواغ عند سقوطها على سطح مناسب.",
        "values": {
            "k": ("أسود", "Black", "لون أسود."), "n": ("بني", "Brown", "لون بني."),
            "b": ("بيج فاتح", "Buff", "لون بيج أو كريمي فاتح."), "h": ("شوكولاتي", "Chocolate", "لون بني داكن."),
            "g": ("أخضر", "Green", "لون أخضر."), "o": ("برتقالي", "Orange", "لون برتقالي."),
            "u": ("أرجواني", "Purple", "لون أرجواني."), "w": ("أبيض", "White", "لون أبيض."),
            "y": ("أصفر", "Yellow", "لون أصفر."),
        },
    },
    "population": {
        "title": "نمط الانتشار / التجمع",
        "group": "الأبواغ والبيئة",
        "description": "كيفية ظهور الفطر من حيث العدد والتجمع في المنطقة.",
        "values": {
            "a": ("وفيرة", "Abundant", "تظهر بأعداد وفيرة."),
            "c": ("متجمعة", "Clustered", "تظهر في مجموعات متقاربة."),
            "n": ("كثيرة العدد", "Numerous", "توجد أعداد كثيرة من العينات."),
            "s": ("متفرقة", "Scattered", "تظهر متفرقة في المكان."),
            "v": ("عدة عينات", "Several", "تظهر عدة عينات معًا أو في نطاق واحد."),
            "y": ("منفردة", "Solitary", "تظهر العينة منفردة."),
        },
    },
    "habitat": {
        "title": "الموطن أو مكان النمو",
        "group": "الأبواغ والبيئة",
        "description": "نوع البيئة أو المكان الذي سُجل نمو الفطر فيه.",
        "values": {
            "g": ("بين الأعشاب", "Grasses", "ينمو في مناطق الأعشاب."),
            "l": ("بين الأوراق", "Leaves", "ينمو بين الأوراق المتساقطة أو المتراكمة."),
            "m": ("في المروج", "Meadows", "ينمو في المروج والمساحات العشبية المفتوحة."),
            "p": ("بجوار المسارات", "Paths", "ينمو قرب المسارات أو الطرق."),
            "u": ("في مناطق حضرية", "Urban", "سُجل في بيئة حضرية."),
            "w": ("في أماكن المخلفات", "Waste", "سُجل في أماكن بها مخلفات أو مواد متحللة."),
            "d": ("في الغابات", "Woods", "ينمو في المناطق الخشبية أو الغابات."),
        },
    },
}

GROUP_ORDER = [
    "القبعة",
    "الصفائح أسفل القبعة",
    "الساق",
    "الغشاء والحلقة",
    "الأبواغ والبيئة",
    "خصائص أخرى",
]

# ----------------------------- Styling -----------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Cairo', 'Segoe UI', Tahoma, sans-serif; }
    .stApp { background: radial-gradient(circle at 85% 0%, #183b32 0, #0b1c19 38%, #081311 100%); color: #edf7f0; }
    [data-testid="stHeader"] { background: rgba(0,0,0,0); }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #102820, #0b1b17); border-left: 1px solid #25483b; }
    [data-testid="stSidebar"] * { color: #eaf5ee; }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1280px; }
    h1, h2, h3, p, label, .stMarkdown { text-align: right; }
    .hero { background: linear-gradient(120deg, rgba(31,91,65,.95), rgba(18,49,39,.96)); border: 1px solid rgba(153,219,176,.24); border-radius: 24px; padding: 30px 32px; box-shadow: 0 18px 55px rgba(0,0,0,.22); margin-bottom: 22px; }
    .hero-kicker { color: #b8e8c7; font-size: .88rem; letter-spacing: .08em; font-weight: 700; }
    .hero h1 { color: #fff; font-size: clamp(2rem, 4vw, 3.2rem); margin: 7px 0 8px; font-weight: 800; }
    .hero p { color: #d6e9dc; font-size: 1.02rem; margin: 0; line-height: 1.9; }
    .metric-card { background: rgba(255,255,255,.055); border: 1px solid rgba(180,220,195,.16); padding: 17px 18px; border-radius: 18px; min-height: 105px; }
    .metric-label { color: #b9d4c2; font-size: .86rem; }
    .metric-value { color: #fff; font-size: 1.65rem; font-weight: 800; margin-top: 5px; }
    .section-card { background: rgba(18,45,36,.72); border: 1px solid rgba(157,207,174,.17); border-radius: 20px; padding: 20px 22px; margin: 12px 0; }
    .section-title { font-size: 1.18rem; font-weight: 800; color: #d5f5df; margin-bottom: 3px; }
    .section-subtitle { color: #a9c7b4; font-size: .88rem; margin-bottom: 14px; }
    .hint { color: #b8d2c1; font-size: .82rem; line-height: 1.8; margin-top: -4px; }
    .stSelectbox label { color: #e6f5eb !important; font-weight: 700 !important; }
    .stSelectbox [data-baseweb="select"] > div { background: #f2f8f3; color: #173126; border-radius: 12px; border: 1px solid #b7d6c1; }
    .stSelectbox [data-baseweb="select"] * { color: #173126 !important; }
    .stButton > button { background: linear-gradient(90deg, #78d69a, #40ad73); color: #082116; border: 0; border-radius: 13px; padding: .72rem 1.5rem; font-weight: 800; width: 100%; transition: .2s; }
    .stButton > button:hover { background: linear-gradient(90deg, #91e7ad, #58c98a); color: #082116; transform: translateY(-1px); }
    .result-safe { background: rgba(210,165,55,.12); border: 1px solid rgba(238,195,90,.45); border-radius: 18px; padding: 22px; }
    .result-danger { background: rgba(205,76,76,.12); border: 1px solid rgba(236,112,112,.45); border-radius: 18px; padding: 22px; }
    .result-title { font-size: 1.45rem; font-weight: 800; color: #fff; }
    .result-note { color: #f3dfc3; line-height: 1.9; margin-top: 8px; }
    .small-note { color: #a9c5b3; font-size: .82rem; line-height: 1.9; }
    div[data-testid="stExpander"] { background: rgba(255,255,255,.035); border: 1px solid rgba(169,213,184,.16); border-radius: 14px; }
    div[data-testid="stTabs"] button { color: #d9eee0; font-weight: 700; }
    .dictionary-code { color: #bceac9; font-weight: 800; direction: ltr; display: inline-block; min-width: 24px; }
    .footer { text-align: center; color: #88a997; padding-top: 28px; font-size: .82rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="جارٍ تحميل النموذج وملفات المعالجة...")
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    encoders = joblib.load(ENCODERS_PATH)
    return model, scaler, encoders


def get_display_name(feature_key: str, code: str) -> str:
    feature = FEATURES.get(feature_key, {})
    value = feature.get("values", {}).get(str(code))
    if value:
        return value[0]
    return f"قيمة غير موثقة ({code})"


def render_feature_selector(feature_key: str, encoders: dict) -> str:
    meta = FEATURES[feature_key]
    available_codes = [str(code) for code in encoders[feature_key].classes_]
    # Keep exactly the categories supported by the encoder bundled with this project.
    labels = {code: get_display_name(feature_key, code) for code in available_codes}
    selected_code = st.selectbox(
        meta["title"],
        options=available_codes,
        format_func=lambda code: labels[str(code)],
        key=f"feature_{feature_key}",
        help=meta["description"],
    )
    value_meta = meta.get("values", {}).get(str(selected_code))
    if value_meta:
        arabic_name, english_name, explanation = value_meta
        st.markdown(
            f'<div class="hint">{html.escape(explanation)}<br>المصطلح: {html.escape(english_name)} · رمز الداتا الأصلي: <bdi>{html.escape(str(selected_code))}</bdi></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown('<div class="hint">لا يوجد شرح تفصيلي لهذه القيمة في قاموس الواجهة الحالي.</div>', unsafe_allow_html=True)
    return str(selected_code)


def render_dictionary(encoders: dict):
    st.markdown("## 📚 قاموس الخصائص والرموز")
    st.write("هنا تقدر تفهم كل خاصية في مجموعة البيانات، ومعنى كل رمز قبل استخدامه في الاختيارات.")
    for group in GROUP_ORDER:
        keys = [key for key, meta in FEATURES.items() if meta["group"] == group and key in encoders]
        if not keys:
            continue
        with st.expander(f"{group} — {len(keys)} خصائص", expanded=False):
            for key in keys:
                meta = FEATURES[key]
                st.markdown(f"**{meta['title']}**  \n{meta['description']}")
                rows = []
                for code in encoders[key].classes_:
                    code = str(code)
                    value = meta.get("values", {}).get(code)
                    if value:
                        arabic, english, explanation = value
                    else:
                        arabic, english, explanation = f"قيمة غير موثقة ({code})", "Not documented", "لم يرد شرح هذه القيمة ضمن قاموس البيانات المستخدم هنا."
                    rows.append({"الرمز الأصلي": code, "المعنى بالعربية": arabic, "المصطلح الإنجليزي": english, "التوضيح": explanation})
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
                st.divider()


# ----------------------------- Main selection page -----------------------------
# Keep the existing Mushroom Classification code below unchanged.
if "app_page" not in st.session_state:
    st.session_state["app_page"] = "home"

if st.session_state["app_page"] == "home":
    st.markdown(
        """
        <style>
        .home-wrap { direction: rtl; text-align: right; }
        .home-hero {
            background: linear-gradient(120deg, rgba(31,91,65,.97), rgba(18,49,39,.98));
            border: 1px solid rgba(153,219,176,.25); border-radius: 26px;
            padding: clamp(24px, 4vw, 42px); margin: 12px 0 26px;
            box-shadow: 0 18px 55px rgba(0,0,0,.22);
        }
        .home-hero .eyebrow { color: #b8e8c7; font-size: .88rem; font-weight: 800; letter-spacing: .08em; }
        .home-hero h1 { color: #fff; font-size: clamp(2rem, 5vw, 3.1rem); font-weight: 800; margin: 8px 0; }
        .home-hero p { color: #d6e9dc; font-size: 1.02rem; line-height: 1.9; margin: 0; }
        .home-card {
            min-height: 220px; height: 100%; box-sizing: border-box;
            background: rgba(18,45,36,.78); border: 1px solid rgba(157,207,174,.2);
            border-radius: 22px; padding: 25px; margin-bottom: 12px;
            transition: transform .22s ease, border-color .22s ease, box-shadow .22s ease;
        }
        .home-card:hover { transform: translateY(-4px); border-color: rgba(120,214,154,.65); box-shadow: 0 14px 32px rgba(0,0,0,.2); }
        .home-card h2 { color: #f3fff6; font-size: 1.35rem; margin: 12px 0 8px; }
        .home-card p { color: #b9d4c2; line-height: 1.85; margin-bottom: 15px; }
        .home-icon { font-size: 2.2rem; }
        .home-status { display: inline-block; padding: 5px 11px; border-radius: 999px; font-size: .78rem; font-weight: 800; }
        .home-status.available { background: rgba(120,214,154,.15); color: #9ce9b5; border: 1px solid rgba(120,214,154,.35); }
        .home-status.soon { background: rgba(238,195,90,.12); color: #f2d58c; border: 1px solid rgba(238,195,90,.3); }
        .home-foot { color: #88a997; text-align: center; margin-top: 28px; font-size: .82rem; }
        @media (max-width: 640px) { .home-card { min-height: 190px; padding: 20px; } }
        </style>
        <div class="home-wrap">
          <section class="home-hero">
            <div class="eyebrow">MACHINE LEARNING · PROJECT HUB</div>
            <h1>مرحبًا بك في منصة التصنيف الذكي</h1>
            <p>اختر التطبيق الذي تريد استخدامه. يمكنك البدء بتصنيف الفطر الآن، أو استكشاف ميزة توقع نضج الفاكهة عند إتاحتها مستقبلًا.</p>
          </section>
        </div>
        """,
        unsafe_allow_html=True,
    )

    mushroom_col, fruit_col = st.columns(2, gap="large")

    with mushroom_col:
        st.markdown(
            """
            <div class="home-card" dir="rtl">
              <div class="home-icon">🍄</div>
              <span class="home-status available">متاح الآن · AVAILABLE</span>
              <h2>Mushroom Classification</h2>
              <p>أدخل الخصائص الوصفية لعينة الفطر، واستعرض الفئة التي يتوقعها نموذج التصنيف، مع شرح الخصائص والرموز.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("فتح نظام تصنيف الفطر ←", key="open_mushroom_system", use_container_width=True):
            st.session_state["app_page"] = "mushroom"
            st.rerun()

    with fruit_col:
        st.markdown(
            """
            <div class="home-card" dir="rtl">
              <div class="home-icon">🍎</div>
              <span class="home-status soon">قريبًا · COMING SOON</span>
              <h2>Fruit Ripeness Prediction</h2>
              <p>ميزة مستقبلية تهدف إلى توقع درجة نضج الفاكهة. لم يتم تنفيذ هذه الخاصية بعد، وستكون متاحة في تحديث لاحق.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button("Coming Soon", key="fruit_coming_soon", disabled=True, use_container_width=True)

    st.markdown('<div class="home-foot">Machine Learning Project · اختر إحدى الخدمات للمتابعة</div>', unsafe_allow_html=True)
    st.stop()

# Small navigation control; the original classification interface below remains intact.
if st.button("← العودة إلى الصفحة الرئيسية", key="back_to_main_selection"):
    st.session_state["app_page"] = "home"
    st.rerun()

# ----------------------------- Load project files -----------------------------
try:
    model, scaler, encoders = load_artifacts()
except Exception as exc:
    st.error("تعذر تحميل ملفات النموذج. تأكد أن app.py والملفات التالية موجودة في نفس المجلد: xgb_model.pkl وscaler.pkl وencoders.pkl.")
    with st.expander("تفاصيل الخطأ للمساعدة في الحل"):
        st.code(str(exc))
    st.stop()

feature_columns = [column for column in encoders if column != "class"]
missing_metadata = [column for column in feature_columns if column not in FEATURES]
if missing_metadata:
    st.warning("بعض خصائص النموذج ليس لها ترجمة في الواجهة: " + ", ".join(missing_metadata))

# ----------------------------- Hero -----------------------------
st.markdown(
    """
    <div class="hero" dir="rtl">
      <div class="hero-kicker">MACHINE LEARNING · INTERACTIVE DEMO</div>
      <h1>🍄 Mushroom Insight</h1>
      <p>واجهة تفاعلية لفهم خصائص عيّنات الفطر واستعراض تصنيف النموذج، مع استبدال الرموز المختصرة في البيانات بأسماء واضحة وشرح عربي لكل اختيار.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Dataset overview from the actual CSV bundled with the project.
try:
    dataset = pd.read_csv(DATA_PATH)
    total_rows = len(dataset)
    total_features = len([c for c in dataset.columns if c != "class"])
    edible_count = int((dataset["class"] == "e").sum()) if "class" in dataset else None
    poisonous_count = int((dataset["class"] == "p").sum()) if "class" in dataset else None
except Exception:
    dataset = None
    total_rows, total_features, edible_count, poisonous_count = "—", len(feature_columns), None, None

metric_cols = st.columns(4)
metrics = [
    ("عدد السجلات", f"{total_rows:,}" if isinstance(total_rows, int) else total_rows),
    ("عدد الخصائص", str(total_features)),
    ("فئة Edible في البيانات", f"{edible_count:,}" if edible_count is not None else "—"),
    ("فئة Poisonous في البيانات", f"{poisonous_count:,}" if poisonous_count is not None else "—"),
]
for col, (label, value) in zip(metric_cols, metrics):
    with col:
        st.markdown(f'<div class="metric-card" dir="rtl"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>', unsafe_allow_html=True)

st.warning(
    "تنبيه سلامة مهم: هذه أداة تعليمية لتجربة نموذج تصنيف على بيانات تاريخية فقط. لا تستخدم النتيجة لتحديد ما إذا كان فطر حقيقي صالحًا للأكل؛ لا توجد طريقة آمنة لاتخاذ هذا القرار اعتمادًا على هذا التطبيق أو على مظهر الفطر وحده.",
    icon="⚠️",
)

prediction_tab, dictionary_tab, project_tab = st.tabs(["🔎 تجربة التصنيف", "📚 شرح الرموز والخصائص", "ℹ️ عن المشروع"])

with prediction_tab:
    st.markdown("## أدخل خصائص العينة")
    st.markdown("<div class='small-note'>اختَر وصفًا واضحًا لكل خاصية. الواجهة تعرض الاسم العربي، وتحت كل اختيار ستجد شرحًا مبسطًا والرمز الأصلي الذي يستخدمه ملف البيانات.</div>", unsafe_allow_html=True)
    selected_features = {}
    for group in GROUP_ORDER:
        group_keys = [key for key in feature_columns if key in FEATURES and FEATURES[key]["group"] == group]
        if not group_keys:
            continue
        st.markdown(f'<div class="section-card" dir="rtl"><div class="section-title">{group}</div><div class="section-subtitle">{len(group_keys)} خصائص ضمن هذا القسم</div>', unsafe_allow_html=True)
        cols = st.columns(2)
        for index, key in enumerate(group_keys):
            with cols[index % 2]:
                selected_features[key] = render_feature_selector(key, encoders)
        st.markdown("</div>", unsafe_allow_html=True)

    # Some project versions may contain encoder columns without UI metadata.
    for key in feature_columns:
        if key not in selected_features:
            selected_features[key] = str(encoders[key].classes_[0])

    st.markdown("### جاهز لتجربة النموذج؟")
    predict_clicked = st.button("تحليل الخصائص باستخدام النموذج", type="primary", use_container_width=True)

    if predict_clicked:
        try:
            input_data = pd.DataFrame([selected_features], columns=feature_columns)
            for column in input_data.columns:
                input_data[column] = encoders[column].transform(input_data[column].astype(str))
            scaled_input = scaler.transform(input_data)
            prediction = int(model.predict(scaled_input)[0])
            probabilities = model.predict_proba(scaled_input)[0] if hasattr(model, "predict_proba") else None

            # The bundled training code LabelEncoder maps edible='e' to 0 and poisonous='p' to 1.
            predicted_label = "صالح للأكل حسب تصنيف مجموعة البيانات" if prediction == 0 else "سام حسب تصنيف مجموعة البيانات"
            result_class = "result-safe" if prediction == 0 else "result-danger"
            result_icon = "🍄" if prediction == 0 else "⚠️"
            st.markdown(
                f'<div class="{result_class}" dir="rtl"><div class="result-title">{result_icon} نتيجة النموذج: {predicted_label}</div><div class="result-note">هذه هي الفئة التي اختارها النموذج بناءً على الخصائص التي أدخلتها، وليست حكمًا حقيقيًا على سلامة فطر موجود في الطبيعة.</div></div>',
                unsafe_allow_html=True,
            )
            if probabilities is not None:
                class_labels = list(getattr(model, "classes_", range(len(probabilities))))
                probability_rows = []
                for class_id, probability in zip(class_labels, probabilities):
                    label = "Edible — صالح للأكل في بيانات التدريب" if int(class_id) == 0 else "Poisonous — سام في بيانات التدريب"
                    probability_rows.append({"الفئة": label, "قيمة النموذج": f"{float(probability) * 100:.2f}%"})
                st.markdown("#### توزيع درجات النموذج للفئات")
                st.dataframe(pd.DataFrame(probability_rows), hide_index=True, use_container_width=True)
                st.caption("هذه الدرجات ناتجة عن النموذج ولا تمثل احتمالًا طبيًا أو ضمانًا لسلامة العينة.")
        except Exception as exc:
            st.error("حدثت مشكلة أثناء تجهيز المدخلات أو تنفيذ التنبؤ. راجع تفاصيل الخطأ أدناه.")
            with st.expander("تفاصيل الخطأ"):
                st.code(str(exc))

with dictionary_tab:
    render_dictionary(encoders)

with project_tab:
    st.markdown("## عن Mushroom Classification")
    st.write("المشروع يستخدم بيانات فطر ذات خصائص وصفية، ويشغّل نموذج XGBoost محفوظًا مسبقًا لتجربة التصنيف. أُضيفت هذه الواجهة لتسهيل قراءة الخصائص بدلًا من التعامل المباشر مع رموز حرفية مثل x وs وn.")
    st.markdown("### خطوات عمل الواجهة")
    st.markdown(
        """
        1. تختار وصف كل خاصية باللغة العربية.
        2. تربط الواجهة الوصف العربي بالرمز الأصلي المطابق له في مجموعة البيانات.
        3. يحوّل `LabelEncoder` القيم إلى التمثيل الرقمي الذي يتوقعه النموذج.
        4. يطبّق `StandardScaler` المعالجة المحفوظة في المشروع.
        5. يخرج نموذج XGBoost الفئة المتوقعة.
        """
    )
    st.markdown("### التقنيات المستخدمة")
    st.markdown("`Python` · `Pandas` · `Scikit-learn` · `XGBoost` · `Joblib` · `Streamlit`")
    st.markdown("### مصدر معاني الرموز")
    st.markdown("تم إعداد الأسماء والتفسيرات اعتمادًا على وصف خصائص مجموعة بيانات Mushroom في مستودع UCI Machine Learning Repository.")
    st.markdown("[فتح توثيق مجموعة البيانات في UCI](https://archive.ics.uci.edu/dataset/73/mushroom)")

st.markdown('<div class="footer">Mushroom Insight · واجهة تعليمية لمشروع تصنيف الفطر · لا تستخدم للتأكد من صلاحية الفطر للأكل</div>', unsafe_allow_html=True)
