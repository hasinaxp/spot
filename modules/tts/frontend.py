"""Text -> phonemes for English + Hinglish (romanised Hindi) + Devanagari.
Force a language with a suffix: "main|hi", "main|en"."""

import json
import os
import re
import functools
from ..common.paths import LEXICON as LEX, need

EN, HI, PU = 0, 1, 2

# Common Hinglish words -> Devanagari. These never mean the English word in this domain.
COMMON_WORDS = """
hai=है  hain=हैं  hoon=हूँ  hun=हूँ  hu=हूँ  tha=था  thi=थी  thhe=थे  ka=का
ki=की  ke=के  ko=को  ne=ने  mein=में  mei=में  mai=मैं  nahi=नहीं  nahin=नहीं
nai=नहीं  nhi=नहीं  kya=क्या  kyu=क्यों  kyun=क्यों  kyon=क्यों  kaise=कैसे
kaisa=कैसा  kaisi=कैसी  kab=कब  kahan=कहाँ  kaha=कहाँ  kaun=कौन  kitna=कितना
kitne=कितने  kitni=कितनी  aap=आप  aapka=आपका  aapke=आपके  aapki=आपकी
aapko=आपको  tum=तुम  tumhara=तुम्हारा  tumhare=तुम्हारे  tumhari=तुम्हारी
tumhe=तुम्हें  tu=तू  tera=तेरा  tere=तेरे  teri=तेरी  mera=मेरा  mere=मेरे
meri=मेरी  mujhe=मुझे  mujhse=मुझसे  hum=हम  humein=हमें  hume=हमें
hamara=हमारा  humara=हमारा  hamare=हमारे  humare=हमारे  hamari=हमारी
humari=हमारी  yeh=ये  ye=ये  woh=वो  wo=वो  voh=वो  uska=उसका  uske=उसके
uski=उसकी  usko=उसको  iska=इसका  iske=इसके  iski=इसकी  isko=इसको  unka=उनका
unke=उनके  unki=उनकी  unko=उनको  inka=इनका  aur=और  lekin=लेकिन  magar=मगर
agar=अगर  kyunki=क्योंकि  kyuki=क्योंकि  toh=तो  bhi=भी  sab=सब  sabhi=सभी
kuch=कुछ  kuchh=कुछ  koi=कोई  bahut=बहुत  bohot=बहुत  bahot=बहुत  bhut=बहुत
thoda=थोड़ा  thodi=थोड़ी  thode=थोड़े  zyada=ज़्यादा  jyada=ज़्यादा
accha=अच्छा  acha=अच्छा  achha=अच्छा  acche=अच्छे  achhe=अच्छे  acchi=अच्छी
achhi=अच्छी  theek=ठीक  thik=ठीक  sahi=सही  galat=गलत  raha=रहा  rahe=रहे
rahi=रही  gaya=गया  gaye=गए  gayi=गई  gya=गया  hua=हुआ  hue=हुए  hui=हुई
hota=होता  hote=होते  hoti=होती  hoga=होगा  hogi=होगी  honge=होंगे  kar=कर
karo=करो  karna=करना  karne=करने  karta=करता  karte=करते  karti=करती
karke=करके  kiya=किया  kiye=किए  karenge=करेंगे  karega=करेगा  karunga=करूँगा
karungi=करूँगी  kijiye=कीजिए  diya=दिया  diye=दिए  dena=देना  dega=देगा
denge=देंगे  lena=लेना  liya=लिया  liye=लिए  lete=लेते  jaise=जैसे  jaisa=जैसा
waise=वैसे  vaise=वैसे  aise=ऐसे  aisa=ऐसा  aisi=ऐसी  jab=जब  tab=तब  ab=अब
abhi=अभी  phir=फिर  fir=फिर  yahan=यहाँ  yaha=यहाँ  wahan=वहाँ  waha=वहाँ
kal=कल  aaj=आज  jo=जो  jis=जिस  jiska=जिसका  jisse=जिससे  kisi=किसी  kis=किस
apna=अपना  apne=अपने  apni=अपनी  wala=वाला  wale=वाले  wali=वाली  vala=वाला
sakta=सकता  sakte=सकते  sakti=सकती  chahiye=चाहिए  chahte=चाहते  chahta=चाहता
matlab=मतलब  yaar=यार  bhai=भाई  dost=दोस्त  haan=हाँ  han=हाँ  ji=जी
namaste=नमस्ते  dekho=देखो  dekhna=देखना  dekhte=देखते  dekha=देखा  suno=सुनो
bolo=बोलो  bola=बोला  bolte=बोलते  bata=बता  batao=बताओ  batana=बताना
samajh=समझ  samjho=समझो  pata=पता  chalo=चलो  chal=चल  chalte=चलते  jata=जाता
jaata=जाता  jate=जाते  jaate=जाते  jati=जाती  jaana=जाना  jana=जाना  jao=जाओ
aata=आता  aate=आते  aati=आती  aana=आना  aaya=आया  aao=आओ  baat=बात
baatein=बातें  kaam=काम  ghar=घर  log=लोग  logon=लोगों  din=दिन  raat=रात
saal=साल  paisa=पैसा  paise=पैसे  baad=बाद  pehle=पहले  pahle=पहले  saath=साथ
sath=साथ  andar=अंदर  bahar=बाहर  upar=ऊपर  neeche=नीचे  niche=नीचे  ek=एक
teen=तीन  chaar=चार  paanch=पाँच  bilkul=बिल्कुल  shukriya=शुक्रिया
dhanyavaad=धन्यवाद  zindagi=ज़िंदगी  pyaar=प्यार  pyar=प्यार  wahi=वही
yahi=यही  sirf=सिर्फ़  bas=बस  na=ना  hi=ही  se=से  pe=पे  tak=तक  bol=बोल
mast=मस्त  baje=बजे  wapas=वापस  vapas=वापस  dunga=दूँगा  dungi=दूँगी
lunga=लूँगा  lungi=लूँगी  jaunga=जाऊँगा  jaungi=जाऊँगी  jaega=जाएगा
jayega=जाएगा  jaayega=जाएगा  jayenge=जाएंगे  aayega=आएगा  aaunga=आऊँगा
milega=मिलेगा  milenge=मिलेंगे  ekdum=एकदम  ekdam=एकदम  bhoolna=भूलना
mehenga=महंगा  mehnga=महंगा  sasta=सस्ता  karwa=करवा  rakh=रख  rakho=रखो
gaana=गाना  khana=खाना  paani=पानी  pani=पानी  maja=मज़ा  maza=मज़ा
mazaa=मज़ा  lagta=लगता  lagti=लगती  laga=लगा  lag=लग  kaafi=काफ़ी  kafi=काफ़ी
isliye=इसलिए  islie=इसलिए  jaldi=जल्दी  dhyan=ध्यान  sawaal=सवाल  sawal=सवाल
jawab=जवाब  shuru=शुरू  khatam=ख़त्म  naam=नाम  soch=सोच  socho=सोचो
sochna=सोचना  bade=बड़े  chote=छोटे  naye=नए  rupaye=रुपए  rupay=रुपए  lo=लो
unhe=उन्हें  unhone=उन्होंने  usne=उसने  isne=इसने  humne=हमने  tumne=तुमने
aapne=आपने  kisne=किसने  inhe=इन्हें  unse=उनसे  usse=उससे  isse=इससे
khud=ख़ुद  hamesha=हमेशा  kabhi=कभी  shayad=शायद  zaroor=ज़रूर  zarurat=ज़रूरत
jarurat=ज़रूरत  naya=नया  nayi=नई  bada=बड़ा  badi=बड़ी  chhota=छोटा
chota=छोटा
"""
COMMON = dict(pair.split('=') for pair in COMMON_WORDS.split())
# English spelling AND Hindi spelling: settled by neighbouring words. (Devanagari, prior toward
# Hindi)
AMBIG = {
    'main': ('मैं', 0),
    'the': ('थे', -3),
    'to': ('तो', -1),
    'me': ('में', -0.5),
    'is': ('इस', -1.5),
    'us': ('उस', -1.5),
    'in': ('इन', -2),
    'are': ('अरे', -3),
    'ho': ('हो', 2),
    'do': ('दो', -0.5),
    'so': ('सो', -3),
    'par': ('पर', 1),
    'use': ('उसे', -1),
    'hi': ('ही', 0),
    'he': ('है', -2),
    'log': ('लोग', 0.8),
    'din': ('दिन', 1.5),
    'jab': ('जब', 1),
    'tab': ('तब', -0.5),
    'kar': ('कर', 2),
    'hum': ('हम', 1),
    'teen': ('तीन', -0.5),
    'sab': ('सब', 2),
    'bus': ('बस', -1.5),
    'bas': ('बस', 2),
    'pe': ('पे', 0.5),
    'man': ('मन', -2),
    'mat': ('मत', 0.5),
    'sun': ('सुन', -1.5),
    'pal': ('पल', 0),
    'ban': ('बन', -1),
    'dam': ('दम', -1),
    'hue': ('हुए', 1),
    'hai': ('है', 3),
    'ab': ('अब', 2),
    'na': ('ना', 1.5),
    'an': ('अन', -4),
    'a': ('आ', -5),
    'i': ('ई', -5),
    'jo': ('जो', 1),
    'chal': ('चल', 2),
    'pass': ('पास', -1.5),
    'paas': ('पास', 3),
    'aim': ('ऐम', -4),
    'kal': ('कल', 3),
    'ki': ('की', 3),
    'sir': ('सर', -3),
    'as': ('आस', -4),
    'at': ('अट', -4),
    'be': ('बे', -4),
    'or': ('और', -1.5),
    'on': ('ऑन', -4),
    'it': ('इट', -4),
    'some': ('सम', -4),
    'sub': ('सब', -1),
    'bat': ('बात', -1),
    'baat': ('बात', 3),
    'kam': ('कम', 2),
    'tum': ('तुम', 3),
    'dil': ('दिल', 2),
    'maine': ('मैंने', 2),
    'say': ('से', -4),
    'lay': ('ले', -3),
    'le': ('ले', 1),
    'de': ('दे', 1),
    'ye': ('ये', 2),
    'per': ('पर', -2),
    'pay': ('पे', -3),
    'gay': ('गए', -3),
    'toe': ('तो', -4),
    'door': ('दूर', -2),
    'tha': ('था', 3),
    'aye': ('आए', 0),
    'ja': ('जा', 1.5),
    'aa': ('आ', 2),
    'raj': ('राज', 1),
    'jan': ('जान', -1),
    'jaan': ('जान', 3),
}
WEAK = {'the': 'ðə', 'a': 'ə', 'an': 'ən', 'to': 'tə', 'of': 'əv', 'and': 'ænd', 'i': 'aɪ'}
PUNCT = {
    '।': '.',
    '…': ',',
    '—': ',',
    '–': ',',
    ';': ',',
    ':': ',',
    '"': '',
    '“': '',
    '”': '',
    '(': ',',
    ')': ',',
}
TOK = re.compile(
    r"[\u0900-\u097F]+"  # Devanagari word
    r"|[A-Za-z]+(?:'[A-Za-z]+)*(?:\|(?:hi|en))?"  # Latin word, maybe with a |hi or |en suffix
    r"|\d+(?:[.,]\d+)*%?"  # number
    r"|[.,!?;:।…—–()\-\"“”₹$]"  # punctuation
)


@functools.lru_cache(1)
def lexicon():
    return json.load(open(need(LEX), encoding='utf8'))


# last-resort romanised Hindi -> Devanagari for words in neither lexicon
_C = [
    ('chh', 'छ'),
    ('ksh', 'क्ष'),
    ('kh', 'ख'),
    ('gh', 'घ'),
    ('ch', 'च'),
    ('jh', 'झ'),
    ('th', 'थ'),
    ('dh', 'ध'),
    ('ph', 'फ'),
    ('bh', 'भ'),
    ('sh', 'श'),
    ('gy', 'ज्ञ'),
    ('k', 'क'),
    ('q', 'क'),
    ('g', 'ग'),
    ('c', 'क'),
    ('j', 'ज'),
    ('t', 'त'),
    ('d', 'द'),
    ('n', 'न'),
    ('p', 'प'),
    ('f', 'फ़'),
    ('b', 'ब'),
    ('m', 'म'),
    ('y', 'य'),
    ('r', 'र'),
    ('l', 'ल'),
    ('v', 'व'),
    ('w', 'व'),
    ('s', 'स'),
    ('h', 'ह'),
    ('z', 'ज़'),
    ('x', 'क्स'),
]
_V = [
    ('aa', 'आ', 'ा'),
    ('ee', 'ई', 'ी'),
    ('oo', 'ऊ', 'ू'),
    ('ai', 'ऐ', 'ै'),
    ('au', 'औ', 'ौ'),
    ('ou', 'औ', 'ौ'),
    ('a', 'अ', ''),
    ('i', 'इ', 'ि'),
    ('u', 'उ', 'ु'),
    ('e', 'ए', 'े'),
    ('o', 'ओ', 'ो'),
]
_END = [
    ('unga', 'ूँगा'),
    ('ungi', 'ूँगी'),
    ('oonga', 'ूँगा'),
    ('enge', 'ेंगे'),
    ('oon', 'ूँ'),
    ('ein', 'ें'),
    ('on', 'ों'),
]


def rule_translit(w):
    for r, d in _END:
        if w.endswith(r) and len(w) > len(r) + 1 and w[-len(r) - 1] not in 'aeiou':
            return rule_translit(w[: -len(r)] + 'e')[:-1] + d
    out, i, prev = '', 0, False
    while i < len(w):
        for r, ind, mat in _V:
            if w.startswith(r, i):
                end = i + len(r) == len(w)
                if end and r in ('a', 'i', 'u'):
                    ind, mat = {'a': ('आ', 'ा'), 'i': ('ई', 'ी'), 'u': ('ऊ', 'ू')}[r]
                out += mat if prev else ind
                prev = False
                i += len(r)
                break
        else:
            for r, d in _C:
                if w.startswith(r, i):
                    out += ('्' if prev else '') + d
                    prev = True
                    i += len(r)
                    break
            else:
                i += 1
    return out


def _score(w):
    """>0 Hindi, <0 English, with magnitude as confidence."""
    if w in AMBIG:
        return AMBIG[w][1]
    if w in COMMON:
        return 5
    L = lexicon()
    r = L['en'].get(w)
    h = w in L['hi']
    if r is not None and r < 20000:
        return -4 if r < 8000 or not h else -2.5
    if h:
        return 2 if r is not None else 4
    return (
        -2
        if r is not None
        else (2 if re.search(r'(aa|bh|dh|kh|gh|jh|chh|iye|unga|enge)', w) else 1)
    )


def tokenize(text):
    """-> [(word_or_punct, lang)], Hindi words in Devanagari."""
    from num2words import num2words

    text = text.replace('’', "'").replace('₹', ' rupees ').replace('&', ' and ')
    raw = []
    for t in TOK.findall(text):
        if t[0].isdigit():
            pct = t.endswith('%')
            n = t.rstrip('%').replace(',', '')
            try:
                s = num2words(float(n) if '.' in n else int(n), lang='en_IN')
            except Exception:
                s = ' '.join(num2words(int(c)) for c in n if c.isdigit())
            raw += re.findall('[a-z]+', s.lower().replace('-', ' ')) + (['percent'] if pct else [])
        elif t == '-':
            continue
        elif t == '$':
            raw.append('dollars')
        else:
            raw.append(t)
    sc = []
    for t in raw:
        if '\u0900' <= t[0] <= '\u0963':
            sc.append(5)
        elif t[0].isalpha():
            w = t.lower()
            sc.append(9 if w.endswith('|hi') else -9 if w.endswith('|en') else _score(w))
        else:
            sc.append(None)
    out = []
    for i, t in enumerate(raw):
        if sc[i] is None:
            p = PUNCT.get(t, t)
            if p and out and out[-1][1] != PU:
                out.append((p, PU))
            continue
        w = t.lower().split('|')[0]
        s = sc[i]
        if '|' not in t and w in AMBIG:
            for step in (-1, 1):  # look outwards, stopping at sentence ends
                for d, k in ((1, 1.0), (2, 0.6), (3, 0.35), (4, 0.2)):
                    j = i + step * d
                    if not 0 <= j < len(raw) or raw[j] in '.?!।':
                        break
                    if sc[j] is None or abs(sc[j]) < 1:
                        continue
                    v = raw[j].lower()
                    # English nouns/verbs drop into Hindi sentences all the time; English
                    # function words don't
                    s += k * (
                        1.5 if sc[j] > 0 else -1.5 if lexicon()['en'].get(v, 1e9) < 150 else -0.4
                    )
        if '\u0900' <= w[0] <= '\u0963':
            out.append((w, HI))
        elif s > 0:
            out.append(
                (
                    (
                        AMBIG[w][0]
                        if w in AMBIG
                        else COMMON.get(w) or lexicon()['hi'].get(w) or rule_translit(w)
                    ),
                    HI,
                )
            )
        elif len(t) > 1 and t.isupper() and lexicon()['en'].get(w, 1e9) > 5000 and len(t) <= 5:
            out += [(c.lower() + '.', EN) for c in t]  # acronym: spell it out
        else:
            out.append((w, EN))
    return out


_be, _cache = {}, {}


def _backend(lang):
    if lang not in _be:
        import espeakng_loader
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
        from phonemizer.backend import EspeakBackend

        EspeakWrapper.set_library(espeakng_loader.get_library_path())
        if hasattr(EspeakWrapper, 'set_data_path'):
            EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
        _be[lang] = EspeakBackend(
            'hi' if lang == HI else 'en-us', with_stress=True, language_switch='remove-flags'
        )
    return _be[lang]


def warm(pairs):
    """Phonemise many (word, lang) at once; the cache makes later calls instant."""
    for lang in (EN, HI):
        ws = sorted({w for w, l in pairs if l == lang and (w, l) not in _cache})
        if ws:
            for w, p in zip(ws, _backend(lang).phonemize(ws, strip=True)):
                p = WEAK.get(w, p) if lang == EN else p
                _cache[(w, lang)] = re.sub(r'[\s\-_\d]', '', p)


VOCAB = ['<pad>', ' ', '.', ',', '!', '?'] + list(
    "abcdefhijklmnopqrstuvwxyz"
    "æçðøħŋœɐɑɒɓɔɕɖɗəɚɛɜɝɟɡɣɪɨɫɬɭɯɱɲɳɹɻɽɾʀʁʂʃʈʊʋʌʒʔʰʱʲʷˈˌːβθχᵻg"
    "\u0303\u0329\u032a\u0306"
)
SID = {}
for _i, _c in enumerate(VOCAB):
    SID.setdefault(_c, _i)


def encode(text, toks=None):
    """-> phoneme ids, language ids, readable string."""
    toks = toks or tokenize(text)
    warm([t for t in toks if t[1] != PU])
    import unicodedata

    ids, langs, s = [1], [PU], ' '
    for w, l in toks:
        if l == PU:
            if ids[-1] == 1:
                ids.pop()
                langs.pop()
                s = s[:-1]
            ph = w
        else:
            ph = unicodedata.normalize('NFD', _cache[(w, l)]).replace('c\u0327', '\u00e7')
        for c in ph:
            if c in SID:
                ids.append(SID[c])
                langs.append(l)
                s += c
            elif os.environ.get('FE_DEBUG'):
                print('UNK', repr(c), w)
        ids.append(1)
        langs.append(PU)
        s += ' '
    return ids, langs, s


def build(aksh_zip, cmu, freq):
    import zipfile
    import io

    rank = {l.split()[0]: i for i, l in enumerate(open(freq, encoding='utf8'))}
    cmuw = {l.split()[0].split('(')[0] for l in open(cmu, encoding='utf8')}
    en = {w: rank.get(w, 60000) for w in cmuw if w.replace("'", '').isalpha()}
    pri = {'Dakshina': 3, 'AK-Freq': 3, 'Existing': 2, 'Wikidata': 1}
    from wordfreq import zipf_frequency as zf
    import functools as ft

    fq = ft.lru_cache(None)(lambda h: zf(h, 'hi'))
    best = {}
    z = zipfile.ZipFile(aksh_zip)
    for n in z.namelist():
        if not n.endswith('.json'):
            continue
        for l in io.TextIOWrapper(z.open(n), 'utf8'):
            d = json.loads(l)
            r = d['english word'].lower()
            h = d['native word']
            if not r.isalpha() or not r.isascii() or len(r) < 2:
                continue
            s = (fq(h) + 0.5 * pri.get(d['source'], 1.5), d.get('score') or 0, -len(h))
            if r not in best or s > best[r][0]:
                best[r] = (s, h)
    # an Aksharantar entry for a known English word is usually just the loanword: leave to the
    # scorer
    os.makedirs(os.path.dirname(LEX), exist_ok=True)
    json.dump(
        {'hi': {k: v[1] for k, v in best.items()}, 'en': en},
        open(LEX, 'w', encoding='utf8'),
        ensure_ascii=False,
    )
    print('lexicon', len(best), len(en))


if __name__ == '__main__':
    import sys

    if sys.argv[1] == 'build':
        build(*sys.argv[2:5])
    else:
        for t in sys.argv[1:]:
            k = tokenize(t)
            print(
                t,
                '\n ',
                ' '.join(w + ('/h' if l == HI else '') for w, l in k),
                '\n ',
                encode(t, k)[2],
            )
