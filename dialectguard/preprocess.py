"""Text cleaning for dialectal Arabic chat.   Owner: Khaled

`normalize` is applied to every training example AND to every message typed
into the demo, so the model always sees text prepared the same way.
"""
import re

# Patterns for the things we remove or change. They are used in STEPS below.
_URL = re.compile(r"https?://\S+|www\.\S+|\bURL\b")
_EMAIL = re.compile(r"\S+@\S+\.\S+")
_MENTION = re.compile(r"@\w+|\bUSER\b")
_BREAK = re.compile(r"<LF>|<br\s*/?>|[\r\n\t]+", re.IGNORECASE)
_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_TATWEEL = "\u0640"
# Zero-width and direction marks are sometimes used to dodge word filters.
_INVISIBLE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
# A letter or a symbol repeated three or more times.
_LETTER_RUN = re.compile(r"([^\W\d_])\1{2,}")
_SYMBOL_RUN = re.compile(r"([^\w\s])\1{2,}")
_ARABIC = re.compile(r"[\u0621-\u064A]")
# Arabic writes some letters in several ways; keep one form so a word stays one word.
_LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي",
                          "گ": "ك", "ک": "ك", "ی": "ي"})

# ------------------------------------------------- Franco-Arabic (Arabizi)
# Franco has no standard spelling, so this is approximate: a word list for
# common words (mostly Egyptian), letter rules for everything else.
# Two Latin characters that stand for one Arabic letter (checked first).
_PAIRS = [("3'", "غ"), ("7'", "خ"), ("sh", "ش"), ("ch", "ش"), ("kh", "خ"),
          ("gh", "غ"), ("th", "ث"), ("ou", "و"), ("oo", "و"), ("ee", "ي"),
          ("aa", "ا"), ("ei", "ي"), ("ai", "ي")]
# One Latin letter or digit -> one Arabic letter.
_SINGLE = {"2": "ء", "3": "ع", "4": "ش", "5": "خ", "6": "ط", "7": "ح", "8": "غ",
           "9": "ص", "b": "ب", "c": "ك", "d": "د", "f": "ف", "g": "ج", "h": "ه",
           "i": "ي", "j": "ج", "k": "ك", "l": "ل", "m": "م", "n": "ن", "o": "و",
           "p": "ب", "q": "ق", "r": "ر", "s": "س", "t": "ت", "u": "و", "v": "ف",
           "w": "و", "x": "كس", "y": "ي", "z": "ز"}


def _word_list(table: str) -> dict:
    """'arabic: spelling spelling' lines -> {spelling: arabic}."""
    words = {}
    for line in table.strip().splitlines():
        arabic, spellings = line.split(":")
        words.update({s: arabic.strip() for s in spellings.split()})
    return words


# Spellings that are clearly Franco: seeing one switches conversion on.
_MARKERS = _word_list("""
انت: enta inta ent
انتي: enty inty
انتو: ento entu intu
احنا: e7na ehna
هو: howa huwa
هي: heya hiya
يا: ya yaa
مش: msh mesh mish
ايه: eh eih
ليه: leh leeh
ازاي: ezay ezzay izay
ازيك: ezayak ezayek izayak
كده: keda kda kdh
قوي: awi awy 2awy 2awi
جدا: gedan gdan
اوي: owi
غبي: ghaby ghabi 8aby 8abi
كلب: kalb kalp
حمار: 7omar 7mar homar 7umar
زبالة: zbala zebala zbalah zebalah
اهبل: ahbal ahbl
عبيط: 3abeet 3abet 3bet abeet 3abit
متخلف: motakhalef mot5alef metkhalef mtkhlf
فاشل: fashel fashl
لاعب: la3eb la3ib laa3eb
العاب: al3ab el3ab
تيم: teem
امشي: emshy emshi imshi
اخرس: e5ras ekhras
اسكت: oskot uskut esket
غور: ghor 8or
روح: roo7 ro7
عايز: 3ayez 3ayz 3aiz 3awez 3awz
عايزة: 3ayza 3ayzah
مين: meen
فين: feen
امتى: emta imta
دلوقتي: dlwa2ty delwa2ty delwa2ti dlwqty
عشان: 3ashan 3shan 3alashan
خلاص: khalas 5alas 5alass
ايوه: aywa aiwa
لا: la2 laa
حبيبي: 7abibi habibi 7bibi
صاحبي: sa7by sahby sa7bi sahbi
صباح: saba7 sabah
مساء: masa2 msaa2
الخير: elkheir el5er
خير: 5er kheir
شباب: shabab shbab
يعني: ya3ny ya3ni yaany
حاجة: 7aga haga 7agah
كويس: kwayes kwais kowayes
وحش: we7esh wehesh w7sh
حلو: 7elw helw 7lw
جامد: gamed gamd
بجد: bgad begad bjd
والله: wallahi wlahi wallah walahi
شوية: shwaya shwya shewaya
كمان: kaman kman
برضو: bardo bardu brdo
علشان: 3lshan
معاك: ma3ak m3ak
معايا: ma3aya m3aya
بتاع: bta3 beta3
بتاعك: bta3ak beta3ak
طيب: tayeb taieb
شكرا: shokran shukran
""")
# Common words that are also English or too short to prove anything.
_OTHERS = _word_list("""
انا: ana
بس: bas bs
ولا: wala wla
كل: kol
اللي: elly elli
ال: el al
ده: da dah
دي: di dy
في: fe fi
من: men mn
مع: ma3
على: 3ala 3la
و: w
ما: ma
لو: law
""")
_MARKERS.update(_word_list("""
كسمك: kosomk kosomak kosomek kosomk ksomk ksmk kosmk kosomik
كس امك: kosommak kossomak
احا: a7a
خول: 5awal khawal
شرموطة: sharmota sharmouta sharmoota
متناك: metnak mtnak motnak
عرص: 3ars 3rs
طيزك: tizak teezak 6eezak
"""))
# Every word we can convert directly.
_FRANCO_WORDS = {**_MARKERS, **_OTHERS}
# Everyday English and game words. A Latin-only message made mostly of words
# that are NOT here is treated as Franco.
_ENGLISH = set("""
a about after again all also am an and any are around as ask at away back bad base
be because been before best better big boss bot boy bro but buy by bye call came
can come cool could crazy cry damn day dead defend did die do does done dont down
drop dude each easy end enemy even ever every face fail far fast feel few fight
find fine first fix follow for found friend from fun game gave get give go god
going gonna good got great gun guy guys had haha half hand hard has hate have he
head heal healer health hear hello help her here hey hi him his hit hold home
hope how hp hurt i idk if im in into is it its join joke just keep kid kill know
lag last late later leave left let level life like line little lmao lol long look
loot lose loser lost lot love low luck mad made main make man many map match may
maybe me mean mid mine miss mom more most move much music must my myself name
need never new next nice night no noob not nothing now of off ok okay old omg on
once one only open or other our out over own party pick play player please plz
point push put quit rank rdy ready real really red report rest revive right room
round run rush said same save say see send server she shit shoot shop should show
shut side sit skill so some soon sorry start stay still stop stuff stupid suck
sure take talk team tell than thank thanks that the their them then there these
they thing think this those though time to today told tomorrow too top toxic try
turn two u ugly ultra under until up ur us use very voice wait wanna want war was
watch way we weak weapon well went were what when where which while who why will
win with won work would wow wp wrong wtf ya yeah yes yet you your yours
fuck fucking bitch ass idiot dumb trash garbage kys loser hell
""".split())
# English and gaming words that must stay as they are.
KEEP_LATIN = {"gg", "wp", "noob", "report", "team", "lag", "kill", "game", "play",
              "bro", "ok", "lol", "afk", "ez", "mvp", "bot", "rank", "server",
              "ban", "mic", "hack", "nice", "go", "stop", "the", "you", "are",
              "mp3", "mp4", "mp5", "ak47", "ps3", "ps4", "ps5", "2v2", "5v5",
              "r6", "f2p", "p2w"}
# One Latin word, which may contain digits used as letters (7, 3, 2).
_LATIN_TOKEN = re.compile(r"(?<![A-Za-z0-9'])[A-Za-z0-9']+(?![A-Za-z0-9'])")


# Is this word Franco? A known word, or digits mixed with letters (7abibi).
def _looks_franco(token: str) -> bool:
    token = token.lower()
    if token in KEEP_LATIN:
        return False
    digits_as_letters = (bool(re.search(r"[2356789]", token))
                         and len(re.findall(r"[a-z]", token)) >= 2)
    return token in _MARKERS or digits_as_letters


# One Franco word -> Arabic letters: the word list first, then the letter rules.
def _transliterate(token: str) -> str:
    word = token.lower()
    squeezed = re.sub(r"([a-z])\1{2,}", r"\1", word)  # "yaaaa" -> "ya"
    if squeezed in _FRANCO_WORDS:
        return _FRANCO_WORDS[squeezed]
    out, i = [], 0
    # Walk through the word, trying two-character pairs before single letters.
    while i < len(word):
        for latin, arabic in _PAIRS:
            if word.startswith(latin, i):
                out.append(arabic)
                i += len(latin)
                break
        else:
            char = word[i]
            if char in "aei" and i == 0:
                out.append("ا")
            elif char in "ae":
                # Short vowels are not written in Arabic; a final one usually is.
                if i == len(word) - 1:
                    out.append("ا" if char == "a" else "ه")
            elif char != "'" and not (i and char == word[i - 1] and char.isalpha()):
                out.append(_SINGLE.get(char, char))   # doubled letters written once
            i += 1
    return "".join(out)


def _not_english(text: str) -> bool:
    """A Latin-only message where most words are unknown in English."""
    if _ARABIC.search(text):
        return False
    words = [t.lower() for t in _LATIN_TOKEN.findall(text) if re.search("[a-zA-Z]", t)]
    words = [re.sub(r"([a-z])\1{2,}", r"\1", w) for w in words]
    unknown = [w for w in words if w not in _ENGLISH and w not in KEEP_LATIN
               and len(w) > 2 and not any(c.isdigit() for c in w)]
    return bool(unknown) and len(unknown) * 2 > len(words)


def arabizi_to_arabic(text: str, force: bool = False) -> str:
    """Convert Franco words. Pure-English messages are left untouched.

    `force` converts even without a tell-tale word (used to build training data).
    """
    if not (force or _not_english(text)
            or any(_looks_franco(t) for t in _LATIN_TOKEN.findall(text))):
        return text
    # With no Arabic in it, the whole message is converted, not only the clear words.
    whole_message = not _ARABIC.search(text)

    def convert(match):
        token = match.group(0)
        low = token.lower()
        if low in KEEP_LATIN or token.isdigit():
            return token
        if force or whole_message or _looks_franco(token) or low in _FRANCO_WORDS:
            return _transliterate(token)
        return token

    converted = _LATIN_TOKEN.sub(convert, text)
    return re.sub(r"(?<!\S)ال (?=[\u0621-\u064A])", "ال", converted)  # "el team" -> one word


# The cleaning steps in the order they run. `walkthrough.py` prints them one by one.
STEPS = [
    ("join lines", lambda t: _BREAK.sub(" ", t)),
    ("remove links", lambda t: _URL.sub(" ", t)),
    ("remove email addresses", lambda t: _EMAIL.sub(" ", t)),
    ("remove user mentions", lambda t: _MENTION.sub(" ", t)),
    ("remove invisible marks", lambda t: _INVISIBLE.sub("", t)),
    ("remove diacritics and stretching marks",
     lambda t: _DIACRITICS.sub("", t).replace(_TATWEEL, "")),
    ("convert Franco-Arabic to Arabic letters", arabizi_to_arabic),
    ("unify letter variants, lower case", lambda t: t.translate(_LETTERS).lower()),
    ("open up hashtags", lambda t: t.replace("#", " ").replace("_", " ")),
    ("shorten repeated letters", lambda t: _LETTER_RUN.sub(r"\1\1", t)),   # "يااااا" -> "ياا"
    ("shorten repeated symbols", lambda t: _SYMBOL_RUN.sub(r"\1\1", t)),
    ("tidy spaces", lambda t: " ".join(t.split())),
]


# Everything calls this: it runs the cleaning steps in order.
def normalize(text: str) -> str:
    text = str(text)
    for _, step in STEPS:
        text = step(text)
    return text


def dedup_key(text: str) -> str:
    """Letters only, so punctuation or emoji differences do not hide a copy."""
    cleaned = normalize(text)
    letters = "".join(c for c in cleaned if c.isalpha())
    return re.sub(r"(.)\1+", r"\1", letters) or cleaned
