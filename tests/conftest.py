import pandas as pd
import pytest

INTENTS = {
    "وصول البطاقة": ["وين بطاقتي", "ما وصلتني البطاقة", "متى تصل بطاقتي", "بطاقتي لم تصل بعد"],
    "سعر الصرف": ["ما سعر الصرف اليوم", "كم سعر الدولار", "اريد معرفة سعر الصرف", "سعر الصرف لليورو"],
    "فقدان البطاقة": ["ضاعت بطاقتي", "فقدت بطاقتي", "سرقوا بطاقتي", "لا اجد بطاقتي"],
}


@pytest.fixture
def small_frame():
    rows = [(label, t) for label, texts in INTENTS.items() for t in texts * 3]
    return pd.DataFrame(rows, columns=["label", "text"])
