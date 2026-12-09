import re

_TURKISH_PATTERN = re.compile(
    r"\b("
    r"nedir|anlat|acikla|açıkla|ozetle|özetle|ozet|özet|soru|sinav|sınav|"
    r"merhaba|selam|nasil|nasıl|ornek|örnek|hakkinda|hakkında|kisaca|kısaca|"
    r"demek|icin|için|lutfen|lütfen"
    r")\b",
    re.IGNORECASE,
)


def detect_language(text: str | None) -> str:
    """Detect Arabic, Turkish, or default to English from user text."""
    if not text:
        return "English"

    sample = str(text)

    if any(
        ("\u0600" <= ch <= "\u06FF")
        or ("\u0750" <= ch <= "\u077F")
        or ("\u08A0" <= ch <= "\u08FF")
        for ch in sample
    ):
        return "Arabic"

    if any(ch in "ğĞşŞıİ" for ch in sample):
        return "Turkish"

    if _TURKISH_PATTERN.search(sample):
        return "Turkish"

    return "English"
