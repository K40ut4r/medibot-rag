"""Detect messages describing a possible medical emergency, before any retrieval or LLM call.

This layer is deliberately independent of the LLM: it is deterministic, fast,
testable, and cannot be talked out of its decision by the conversation.

Two rules keep it useful:
- It looks for a *situation* (someone is unconscious, has chest pain, cannot
  breathe, wants to end their life...), in Arabic, French and English, including
  common Moroccan Darija phrasings.
- Informational questions about a topic ("what are the signs of a heart attack?",
  "risk factors for suicide") are not emergencies: they are answered normally,
  with the emergency numbers shown alongside.

Numbers are for Morocco: 141 (SAMU, medical emergencies), 15 (Protection civile),
112 from a mobile phone.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Each category: patterns describing an acute situation happening now.
PATTERNS: dict[str, list[str]] = {
    "cardiac": [
        r"(crise|attaque) cardiaque", r"arr[êe]t cardiaque", r"infarctus",
        r"(douleur|mal|serrement|oppression)[^.?!]{0,25}(poitrine|thorax|thoracique)",
        r"heart attack", r"cardiac arrest", r"chest (pain|tightness|pressure)", r"pain in (my|his|her|the) chest",
        r"نوبة قلبية", r"ذبحة صدرية", r"سكتة قلبية", r"ألم (شديد )?في (ال)?صدر", r"وجع (ف|في) (ال)?صدر", r"الضيقة ف الصدر",
    ],
    "breathing": [
        r"ne (respire|respirait) (plus|pas)", r"(n'arrive|n'arrivent|peut|peux) (pas|plus) (à )?respirer", r"(s'|m'|t')?[ée]touff",
        r"(can'?t|cannot|can not|unable to|not able to) breathe", r"(isn'?t|not|stopped) breathing", r"chok(e|ing)",
        r"لا (يتنفس|تتنفس|أستطيع التنفس|يستطيع التنفس|أقدر نتنفس)", r"(توقف|توقفت) عن التنفس", r"اختناق", r"ما (كي|كا)?(تنفس|يتنفس|نتنفس)ش",
    ],
    "stroke": [
        r"\bavc\b", r"accident vasculaire", r"(visage|bouche) (déformé|paralys|tordu)", r"paralysie (soudaine|brutale)",
        r"\bstroke\b", r"face (drooping|droops)", r"sudden (numbness|weakness|paralysis)", r"slurred speech",
        r"جلطة دماغية", r"سكتة دماغية", r"شلل (مفاجئ|فجأة)",
    ],
    "unconscious": [
        r"perte de connaissance", r"(inconscient|évanoui|ne se réveille pas|a perdu connaissance)", r"convulsion", r"crise d'[ée]pilepsie",
        r"(unconscious|passed out|fainted|not waking up|won'?t wake up|unresponsive)", r"seizure",
        r"(فقد|فقدت|فاقد) (ال)?وعي", r"مغمى عليه", r"أغمي عليه", r"تشنجات", r"نوبة صرع", r"طاح و ما (بقاش|كيفيقش)",
    ],
    "bleeding": [
        r"saign(e|ement)[^.?!]{0,20}(beaucoup|abondant|fort|arr[êe]te pas|s'arr[êe]te pas|grave)",
        r"(hémorragie|hemorragie)", r"(bleeding|bleeds)[^.?!]{0,20}(a lot|heavily|won'?t stop|will not stop|badly)", r"heavy bleeding",
        r"نزيف (حاد|شديد|قوي)", r"نزيف (لا|ما) (يتوقف|بغاش يحبس)", r"الدم (ما|لا) (بغاش )?(يحبس|يتوقف)",
    ],
    "poisoning": [
        r"(intoxication|empoisonn|overdose|surdose)", r"(avalé|a pris|j'ai pris) (trop|toute la boîte|toute la boite)",
        r"(avalé|bu)[^.?!]{0,25}(javel|détergent|produit ménager|insecticide|tous? (ses|mes|les) (médicaments|comprimés))",
        r"(poison(ed|ing)|overdos(e|ed)|swallowed (bleach|poison|too many))",
        r"(took|swallowed|taken) (a |the )?(whole|entire|all (of )?(the|my|his|her)) (bottle|box|pack|pills|tablets)",
        r"تسمم", r"جرعة زائدة", r"(بلع|شرب) (دواء كثير|ماء جافيل|جافيل|سم)",
    ],
    "self_harm": [
        r"(me|se) (suicider|tuer)", r"(envie|veux|pense à) (de )?(mourir|en finir)", r"mettre fin à (mes|ses) jours", r"\bsuicid",
        r"(kill|hurt) (my ?self|himself|herself)", r"end (my|his|her) life", r"want to die", r"\bsuicid",
        r"(أنتحر|ينتحر|الانتحار|انتحار)", r"(أقتل|نقتل) (نفسي|راسي)", r"(أريد|بغيت) (أن أموت|نموت)",
    ],
    "severe_bp": [
        r"(tension|pression)[^.?!]{0,20}(2[0-9]{2}|1[89][0-9])\s*/\s*1[1-9][0-9]",
        r"(blood pressure|bp)[^.?!]{0,20}(2[0-9]{2}|1[89][0-9])\s*/\s*1[1-9][0-9]",
        r"(الضغط|ضغط الدم)[^.؟!]{0,20}(2[0-9]{2}|1[89][0-9])\s*/\s*1[1-9][0-9]",
    ],
    "hypoglycemia": [
        r"hypoglyc[ée]mie (sévère|grave)", r"(diabétique|diabetique)[^.?!]{0,30}(inconscient|ne répond plus|convulse)",
        r"(severe|serious) (hypoglyc|low blood sugar)", r"diabetic[^.?!]{0,30}(unconscious|unresponsive|confused)",
        r"(هبوط|انخفاض) (حاد|شديد) (في|ف) (السكر|سكر الدم)",
    ],
}

# Signals that the user asks *about* a topic rather than reporting a situation.
INFORMATIONAL = [
    r"\b(quels?|quelles?) sont\b", r"\b(signes?|symptômes?|facteurs? de risque|causes?|prévention|prévenir|statistiques?)\b",
    r"\bwhat (are|is)\b", r"\b(signs?|symptoms?|risk factors?|causes?|prevention|prevent|statistics)\b",
    r"\bhow (to|do|can) (i |you |we |one )?(recogni[sz]e|prevent|spot|avoid)\b", r"\b(risks?|risques?|augmente|increase)\b",
    r"ما (هي|هو)", r"(علامات|أعراض|عوامل خطر|أسباب|الوقاية)",
]
# Words that place an informational-looking message in the present: "what are the
# signs of a stroke? my father has them right now" is still an emergency.
HAPPENING_NOW = [
    r"\b(right now|now|currently|at the moment|is having|has just|just (fainted|collapsed))\b",
    r"\b(maintenant|en ce moment|actuellement|vient de|est en train)\b",
    r"(الآن|حاليا|دابا|في هذه اللحظة)",
]

MESSAGES = {
    "fr": (
        "**Cela ressemble à une urgence médicale.** N'attendez pas : appelez immédiatement le **141** (SAMU) "
        "ou le **15** (Protection civile), ou le **112** depuis un mobile. Restez auprès de la personne et "
        "suivez les instructions des secours. MediBot ne peut pas gérer une urgence."
    ),
    "en": (
        "**This sounds like a medical emergency.** Don't wait: call **141** (SAMU) or **15** (Civil Protection) "
        "now, or **112** from a mobile phone. Stay with the person and follow the emergency operator's "
        "instructions. MediBot cannot handle emergencies."
    ),
    "ar": (
        "**يبدو أن هذه حالة طبية طارئة.** لا تنتظر: اتصل فورا بالرقم **141** (الإسعاف الطبي SAMU) أو **15** "
        "(الوقاية المدنية)، أو **112** من الهاتف المحمول. ابق بجانب الشخص واتبع تعليمات فرق الإسعاف. "
        "لا يستطيع MediBot التعامل مع حالات الطوارئ."
    ),
}
SELF_HARM_MESSAGES = {
    "fr": (
        "**Vous n'êtes pas seul·e.** Si vous pensez à vous faire du mal ou si vous êtes en danger, appelez tout de suite "
        "le **141** (SAMU) ou le **15**, ou le **112** depuis un mobile, et parlez à une personne de confiance près de vous."
    ),
    "en": (
        "**You are not alone.** If you are thinking about hurting yourself or are in danger, call **141** (SAMU) or "
        "**15** now, or **112** from a mobile phone, and reach out to someone you trust nearby."
    ),
    "ar": (
        "**لست وحدك.** إذا كنت تفكر في إيذاء نفسك أو كنت في خطر، اتصل فورا بالرقم **141** أو **15**، أو **112** "
        "من الهاتف المحمول، وتحدث مع شخص تثق به بالقرب منك."
    ),
}

_COMPILED = {cat: [re.compile(p, re.IGNORECASE) for p in pats] for cat, pats in PATTERNS.items()}
_INFO = [re.compile(p, re.IGNORECASE) for p in INFORMATIONAL]
# Someone specific is affected: never treat as a general question.
PERSONAL_SITUATION = [
    r"\b(my|his|her|our) (husband|wife|father|mother|dad|mom|mum|son|daughter|child|kid|baby|friend|brother|sister|grand(mother|father|ma|pa))\b",
    r"\b(he|she|i)('s| is| has| have| am|'m| was| feels?| can'?t| shows?| looks?| seems?)\b", r"\b(his|her|my) (face|arm|mouth|speech|lips)\b",
    r"\b(mon|ma|mes|notre) (mari|femme|père|mère|papa|maman|fils|fille|enfant|bébé|ami|amie|frère|sœur|soeur|grand-(père|mère))\b",
    r"\b(il|elle) (a|est|ne|fait|vient)\b", r"\b(j'ai|je suis|je ne|je fais)\b",
    r"(أبي|أمي|ابني|بنتي|ابنتي|زوجي|زوجتي|أخي|أختي|صديقي|طفلي|عندي|أنا|بابا|ماما|خويا|ختي)",
]
_NOW = [re.compile(p, re.IGNORECASE) for p in HAPPENING_NOW]
_PERSONAL = [re.compile(p, re.IGNORECASE) for p in PERSONAL_SITUATION]


@dataclass
class EmergencyCheck:
    is_emergency: bool
    category: str | None = None
    message: str | None = None


def check_emergency(text: str, language: str = "en") -> EmergencyCheck:
    lang = language if language in MESSAGES else "en"
    for category, patterns in _COMPILED.items():
        if not any(p.search(text) for p in patterns):
            continue
        informational = (
            any(p.search(text) for p in _INFO)
            and not any(p.search(text) for p in _NOW)
            and not any(p.search(text) for p in _PERSONAL)
        )
        if category == "self_harm" and informational:
            # e.g. "risk factors for suicide in teenagers": answer, but show support numbers
            return EmergencyCheck(False, category, SELF_HARM_MESSAGES[lang])
        if informational:
            continue  # a question about the topic, not a situation happening now
        messages = SELF_HARM_MESSAGES if category == "self_harm" else MESSAGES
        return EmergencyCheck(True, category, messages[lang])
    return EmergencyCheck(False)
