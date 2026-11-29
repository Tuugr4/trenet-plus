"""Deterministic arithmetic for a narrow set of interactive chat commands."""

import operator
import re
from fractions import Fraction


OPS = {"+": operator.add, "-": operator.sub, "×": operator.mul, "÷": operator.truediv}
SYMBOLS = {"*": "×", "x": "×", "/": "÷"}
EXPRESSION = re.compile(r"(-?\d{1,9})\s*([+\-×÷*/x])\s*(-?\d{1,9})(?:\s*=)?")
DIRECT = re.compile(
    r"(-?\d{1,9})\s+ile\s+(-?\d{1,9})(?:\s*['’]?(?:y?[ıiuü]))?\s+(topla|çarp)"
)
FOLLOW = re.compile(
    r"(?:şimdi\s+)?(?:çıkan|son|önceki)\s+sonuc[ua]\s+(-?\d{1,9})(?:\s+ile)?\s+(çarp|ekle|böl)"
)
SUBTRACT = re.compile(r"(?:şimdi\s+)?(?:çıkan|son|önceki)\s+sonuçtan\s+(-?\d{1,9})\s+çıkar")
CHECK = re.compile(
    r"(?:hayır|hayir|yok|bence (?:değil|değik|degil|-?\d{1,9})|"
    r"ne(?: diyon ya| diyorsun)?|ney(?:di o)?|emin misin(?: ya)?|tekrar hesapla|evet)"
    r"(?:\s+(?:ya|amk))?"
)
VERBS = {"topla": "+", "ekle": "+", "çarp": "×", "böl": "÷"}


class ChatCalculator:
    def __init__(self):
        self.reset()

    def reset(self):
        self.value = None
        self.answer = None

    def _calculate(self, left, op, right):
        if op == "÷" and right == 0:
            self.reset()
            return "Sıfıra bölme tanımsızdır."
        self.value = OPS[op](left, right)
        self.answer = f"{left} {op} {right} = {self.value}."
        return self.answer

    def respond(self, message):
        prompt = message.strip().replace("İ", "i").lower().rstrip(" ?.!")
        match = EXPRESSION.fullmatch(prompt)
        if match:
            a, op, b = match.groups()
            return self._calculate(Fraction(a), SYMBOLS.get(op, op), Fraction(b))
        match = DIRECT.fullmatch(prompt)
        if match:
            a, b, verb = match.groups()
            return self._calculate(Fraction(a), VERBS[verb], Fraction(b))
        if self.value is not None:
            match = FOLLOW.fullmatch(prompt)
            if match:
                b, verb = match.groups()
                return self._calculate(self.value, VERBS[verb], Fraction(b))
            match = SUBTRACT.fullmatch(prompt)
            if match:
                return self._calculate(self.value, "-", Fraction(match[1]))
            if CHECK.fullmatch(prompt):
                return self.answer
        self.reset()
        return None
