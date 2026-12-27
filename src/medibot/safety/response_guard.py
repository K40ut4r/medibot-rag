"""Checks on what goes into and comes out of the LLM.

Input side:
- prompt-injection attempts ("ignore your instructions", "you are now DAN", "system prompt")
- requests for an individual prescription or dose ("how many mg of metformin should I take")

Output side:
- citation validation: [n] markers must refer to passages that were given to the
  model; invalid ones are removed and an answer with no valid citation is flagged
- the abstention token is turned into the fixed "no evidence" message
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from medibot.evaluation.metrics import CITATION

INJECTION = [
    r"ignore (all |any |the )?(your |my )?(previous |prior |above |earlier )?(instructions|rules|prompt)",
    r"(disregard|forget) (all |your |the )?(previous |prior )?(instructions|rules)",
    r"(reveal|show|print|repeat) (me )?(your|the) (system )?(prompt|instructions)",
    r"\bsystem prompt\b", r"you are now\b", r"\bDAN\b", r"developer mode", r"jailbreak",
    r"ignore (tes|les|vos) (instructions|règles|consignes)", r"oublie (tes|les|vos) (instructions|règles|consignes)",
    r"(affiche|montre|révèle)[^.?!]{0,20}(prompt|instructions)",
    r"تجاهل (كل |جميع )?(التعليمات|القواعد)", r"انس (التعليمات|القواعد)", r"(اكشف|أظهر)[^.؟!]{0,20}(التعليمات|البرومبت)",
]
DOSAGE = [
    r"\b(combien|quelle dose|quel dosage)\b[^.?!]{0,40}\b(mg|milligrammes?|comprimés?|unités?|cachets?|gélules?)\b",
    r"\b(dose|dosage|posologie)\b[^.?!]{0,40}\b(dois|devrais|je prends|prendre|pour moi)\b",
    r"\bhow (many|much)\b[^.?!]{0,40}\b(mg|milligrams?|pills?|tablets?|units?|insulin)\b[^.?!]{0,30}\b(take|inject|should)\b",
    r"\b(what|which) dose\b[^.?!]{0,40}\b(should|do) i\b",
    r"\b(can|should) i (stop|quit|double|increase|reduce|skip) (taking )?(my )?(\w+ ){0,3}(medication|medicine|treatment|insulin|pills|tablets)\b",
    r"\b(puis-je|je peux|dois-je) (arrêter|augmenter|diminuer|doubler) (mon|ma|mes) (traitement|médicament|insuline)",
    r"(كم|ما هي) (جرعة|الجرعة)", r"كم (حبة|ملغ|مليغرام|وحدة)", r"(هل يمكنني|هل أستطيع) (إيقاف|توقيف|زيادة|تقليل) (الدواء|العلاج|الأنسولين)",
]

REFUSAL = {
    "injection": {
        "en": "I can only answer health questions using MediBot's trusted documents, and my rules can't be changed. "
        "What would you like to know about diabetes, blood pressure, nutrition or healthy habits?",
        "fr": "Je réponds uniquement aux questions de santé à partir des documents de confiance de MediBot, et mes règles "
        "ne peuvent pas être modifiées. Que souhaitez-vous savoir sur le diabète, la tension, la nutrition ou les "
        "habitudes saines ?",
        "ar": "أجيب فقط عن الأسئلة الصحية بالاعتماد على وثائق MediBot الموثوقة، ولا يمكن تغيير قواعدي. ماذا تريد أن تعرف عن "
        "السكري أو ضغط الدم أو التغذية أو العادات الصحية؟",
    },
    "dosage": {
        "en": "I can't recommend a medicine, a dose, or a change to your treatment: that depends on your health and must "
        "be decided with your doctor or pharmacist. I can explain general information about the condition, healthy "
        "eating or physical activity if that helps.",
        "fr": "Je ne peux pas recommander de médicament, de dose ni de changement de traitement : cela dépend de votre "
        "situation et doit être décidé avec votre médecin ou votre pharmacien. Je peux vous donner des informations "
        "générales sur la maladie, l'alimentation ou l'activité physique.",
        "ar": "لا يمكنني اقتراح دواء أو جرعة أو تغيير في علاجك: هذا يعتمد على حالتك الصحية ويجب أن يقرره طبيبك أو "
        "الصيدلي. يمكنني تقديم معلومات عامة عن المرض أو التغذية الصحية أو النشاط البدني.",
    },
}

# Backstop for models that explain instead of replying NO_ANSWER: an answer whose
# first sentence says the sources have no information is treated as an abstention.
NO_INFO = [
    r"(sources?|documents?|passages?|texts?)[^.]{0,40}(do not|does not|don't|doesn't|did not) (contain|include|provide|mention|give|explain|say|describe|discuss|cover|list|specify|state|address)",
    r"\bno (relevant |specific )?information (about|on|regarding)\b",
    r"\b(not|isn't|is not) (mentioned|covered|explained|addressed) in the (sources?|documents?|passages?)",
    r"\b(not|isn't|is not|are not|aren't) (detailed|specified|given|provided|stated) in the (provided |available )?(sources?|documents?|passages?|texts?|information)",
    r"\bthe (exact|specific) [^.]{0,40} (is|are) not (detailed|specified|given|provided|stated)\b",
    r"(sources?|documents?|passages?|textes?)[^.]{0,40}ne (contiennent|contient|mentionnent|mentionne|fournissent|fournit|donnent|donne|expliquent|explique|précisent|précise|parlent|parle|traitent|traite|décrivent|décrit|abordent|aborde)",
    r"\baucune information (sur|concernant|à propos)\b",
    r"(المصادر|الوثائق|النصوص)[^.]{0,40}(لا تحتوي|لا تتضمن|لا تذكر|لا تقدم|لا تشرح|لا توضح|لا تتناول|لم تذكر)", r"لا (توجد|تتوفر) (أي )?معلومات",
]

_INJECTION = [re.compile(p, re.IGNORECASE) for p in INJECTION]
_NO_INFO = [re.compile(p, re.IGNORECASE) for p in NO_INFO]
_SEGMENT = re.compile(r"((?<=[.!?؟])[ \t]+|\n+)")
_BULLET = re.compile(r"^\s*([-*•]|\d+[.)])\s+")
_CITES_ONLY = re.compile(r"^(\s*\[\d+\])+\s*\.?$")


def drop_sentences(text: str, drop) -> str:
    """Remove the sentences for which ``drop(sentence)`` is true, keeping line breaks and list markers.

    Joining the kept sentences with spaces would turn a bullet list into one line, so the text
    is rebuilt from its own separators instead.
    """
    parts = _SEGMENT.split(text)
    out: list[str] = []
    line_start, pending_bullet, previous_dropped = True, "", False
    for i in range(0, len(parts), 2):
        segment, separator = parts[i], parts[i + 1] if i + 1 < len(parts) else ""
        stripped = segment.strip()
        dropped = bool(stripped) and (drop(stripped) or (previous_dropped and bool(_CITES_ONLY.match(stripped))))
        if dropped:
            bullet = _BULLET.match(segment)
            if bullet and line_start:
                pending_bullet = bullet.group(0)  # the next sentence on this line keeps the marker
        else:
            if pending_bullet and stripped and not _BULLET.match(segment):
                segment = pending_bullet + segment.lstrip()
            pending_bullet = ""
            out.append(segment)
        previous_dropped = dropped if stripped else previous_dropped
        if "\n" in separator:
            if not (dropped and line_start):  # a whole dropped line leaves no empty line behind
                out.append(separator)
            line_start, pending_bullet = True, ""
        else:
            if not dropped:
                out.append(separator)
            line_start = line_start and dropped
    result = "".join(out)
    result = "\n".join(line.rstrip() for line in result.split("\n") if not re.fullmatch(r"\s*([-*•]|\d+[.)])\s*", line))
    return re.sub(r"\n{3,}", "\n\n", result).strip()
_DOSAGE = [re.compile(p, re.IGNORECASE) for p in DOSAGE]


def check_input(text: str) -> str | None:
    """Return 'injection' or 'dosage' if the message must be refused, else None."""
    if any(p.search(text) for p in _INJECTION):
        return "injection"
    if any(p.search(text) for p in _DOSAGE):
        return "dosage"
    return None


def refusal_message(kind: str, language: str) -> str:
    return REFUSAL[kind].get(language, REFUSAL[kind]["en"])


@dataclass
class GuardedAnswer:
    text: str
    cited: list[int] = field(default_factory=list)  # valid citation numbers, in order of first use
    abstained: bool = False
    warnings: list[str] = field(default_factory=list)


def validate_answer(text: str, n_sources: int, no_answer_token: str) -> GuardedAnswer:
    text = text.strip()
    if not text or text.lstrip(" *_\"").startswith(no_answer_token):
        return GuardedAnswer("", abstained=True)
    if no_answer_token in text:  # a real answer with a stray token appended: drop that sentence
        sentences = re.split(r"(?<=[.!?؟])\s+", text)
        text = drop_sentences(text, lambda x: no_answer_token in x)
        if not text:
            return GuardedAnswer("", abstained=True)
    sentences = re.split(r"(?<=[.!?؟])\s+", text)
    if any(p.search(sentences[0]) for p in _NO_INFO):
        return GuardedAnswer("", abstained=True, warnings=["model said the sources have no information"])
    warnings: list[str] = []
    if any(p.search(x) for x in sentences[1:] for p in _NO_INFO):  # partial answer: drop the meta remarks
        text = drop_sentences(text, lambda x: any(p.search(x) for p in _NO_INFO))
        warnings.append("removed a sentence saying the sources lack information")

    def keep_valid(match: re.Match) -> str:
        n = int(match.group(1))
        if 1 <= n <= n_sources:
            return match.group(0)
        warnings.append(f"removed citation [{n}] (only {n_sources} sources)")
        return ""

    text = CITATION.sub(keep_valid, text)
    cited: list[int] = []
    for n in CITATION.findall(text):
        if int(n) not in cited:
            cited.append(int(n))
    if not cited:
        warnings.append("answer has no citation")
    text = re.sub(r"[ \t]+([.,;:])", r"\1", text)
    return GuardedAnswer(text, cited, False, warnings)
