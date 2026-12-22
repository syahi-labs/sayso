"""Everyday Hindi words whose chat spelling is settled.

Most Hindi words come out right by rule. About a quarter of these do not: function words people
spell one fixed way ("mein", not "men"; "hoon", not "hun"; "woh" for वह), words of Persian and
Arabic origin that Whisper often writes without their nukta (जरूर is still "zaroor"), and a few
where the inherent vowel stays or goes against the rule ("rupaye", "kyunki"). The rest are common
words the rules already spell right, listed so their spelling never depends on a rule change, and
so an English word that sounds the same can never take their place: a key in this table is never
looked up as English (दूर is "door", far, not the door of a room).

One line per word: the Roman spelling, then the Devanagari spellings Whisper writes for it. A key
is compared after `convert.fold`, so a line needs only one of ज़रूर / जरूर, हाँ / हां. Never add a
word whose nukta changes its meaning (सजा decorated, सज़ा punishment): `fold` would merge the two.

`NEVER_ENGLISH` lists Devanagari words that are Hindi words as well as the sound of an English one
(बस is "bas", just, far more often than "bus"; लेट is lie down as well as late). They are never
looked up as English: spelled by `HINDI` when it lists them (आई is "aayi"), else by rule.
"""
from __future__ import annotations

from typing import Callable

HINDI = """
hai है
hain हैं
main मैं
mein में
nahi नहीं नही नहीँ
hoon हूँ
haan हाँ
kyun क्यों क्यूँ
kyunki क्योंकि क्यूँकि क्योंकी
woh वह
yeh यह
hum हम
maine मैंने मैने
unhone उन्होंने उन्होने
inhone इन्होंने इन्होने
jinhone जिन्होंने
kisne किसने
humne हमने
behen बहन बहिन
maa माँ
mummy मम्मी
bhaiya भैया
didi दीदी
lakh लाख
rupaye रुपये रुपए रूपये रूपए
rupaya रुपया रूपया
zaroor ज़रूर
zaroori ज़रूरी
zarurat ज़रूरत
zyada ज़्यादा
zara ज़रा
bazaar बाज़ार
intezaar इंतज़ार
intezaam इंतज़ाम
awaaz आवाज़
maza मज़ा
mazaak मज़ाक
roz रोज़
rozana रोज़ाना
sabzi सब्ज़ी
zindagi ज़िंदगी
zameen ज़मीन
hazaar हज़ार
kagaz काग़ज़
naraz नाराज़
darwaza दरवाज़ा
andaza अंदाज़ा
khatam ख़त्म ख़तम
galat ग़लत
galti ग़लती
khush ख़ुश
khushi ख़ुशी
khabar ख़बर
khayal ख़याल ख़्याल
khaas ख़ास
khud ख़ुद
khareed ख़रीद
khareedna ख़रीदना
kharab ख़राब
kharcha ख़र्चा
khatarnak ख़तरनाक
khatra ख़तरा
khaali ख़ाली
khana खाना
garam गरम गर्म
gussa ग़ुस्सा
gareeb ग़रीब
saaf साफ़
maaf माफ़
hafta हफ़्ता
hafte हफ़्ते
safar सफ़र
fikar फ़िकर फ़िक्र
farak फ़र्क़ फ़र्क
fayda फ़ायदा
faisla फ़ैसला
fauran फ़ौरन
filhaal फ़िलहाल
kaafi काफ़ी
tareef तारीफ़
taraf तरफ़
sirf सिर्फ़
lekin लेकिन
aisa ऐसा
waisa वैसा
jaisa जैसा
abhi अभी
kabhi कभी
sabhi सभी
tabhi तभी
yahin यहीं
wahin वहीं
kahin कहीं
toh तो
bhi भी
aur और
pehle पहले
pehla पहला
pehli पहली
sabse सबसे
sath साथ
baat बात
baatein बातें
log लोग
logon लोगों
ghanta घंटा
ghante घंटे
ghanton घंटों
mahina महीना
mahine महीने
saal साल
samay समय
subah सुबह
dopahar दोपहर
shaam शाम
raat रात
kal कल
parson परसों
aaj आज
chahiye चाहिए चाहिये
kijiye कीजिए कीजिये
dijiye दीजिए दीजिये
lijiye लीजिए लीजिये
bataiye बताइए बताइये
suniye सुनिए सुनिये
dekhiye देखिए देखिये
boliye बोलिए बोलिये
aaiye आइए आइये
jaiye जाइए जाइये
baithiye बैठिए बैठिये
rakhiye रखिए रखिये
kariye करिए करिये
hoga होगा
hogi होगी
honge होंगे
hua हुआ
hui हुई
hue हुए
gaya गया
gayi गई गयी
gaye गए गये
aaya आया
aayi आई आयी
aaye आए आये
kiya किया
kiye किए किये
liya लिया
liye लिए लिये
diya दिया
diye दिए दिये
piya पिया
jaaun जाऊँ
jaunga जाऊँगा
jaungi जाऊँगी
aaunga आऊँगा
aaungi आऊँगी
karunga करूँगा
karungi करूँगी
dunga दूँगा
dungi दूँगी
lunga लूँगा
lungi लूँगी
milunga मिलूँगा
bataunga बताऊँगा
batati बताती
apna अपना
apni अपनी
apne अपने
uska उसका
uski उसकी
uske उसके
unka उनका
unki उनकी
unke उनके
iska इसका
iski इसकी
iske इसके
mera मेरा
meri मेरी
mere मेरे
tera तेरा
teri तेरी
tere तेरे
tumhara तुम्हारा
tumhari तुम्हारी
tumhare तुम्हारे
hamara हमारा
hamari हमारी
hamare हमारे
aapka आपका
aapki आपकी
aapke आपके
mujhe मुझे
tujhe तुझे
tumhe तुम्हें
hamein हमें
unhe उन्हें
inhe इन्हें
aapko आपको
isliye इसलिए इसलिये
matlab मतलब
bilkul बिल्कुल बिलकुल
shayad शायद
jaldi जल्दी
dheere धीरे
thoda थोड़ा
thodi थोड़ी
thode थोड़े
bahut बहुत
accha अच्छा
acchi अच्छी
acche अच्छे
theek ठीक
sach सच
sahi सही
kuch कुछ
sab सब
koi कोई
kaun कौन
kis किस
kya क्या
kaise कैसे
kaisa कैसा
kaisi कैसी
kitna कितना
kitni कितनी
kitne कितने
kahan कहाँ
yahan यहाँ
wahan वहाँ
jahan जहाँ
idhar इधर
udhar उधर
kidhar किधर
upar ऊपर
neeche नीचे
andar अंदर
bahar बाहर
aage आगे
peeche पीछे
paas पास
door दूर
saamne सामने
beech बीच
wala वाला
wali वाली
wale वाले
yaar यार
bhai भाई
ghee घी
bewakoof बेवकूफ़
tankhwah तनख़्वाह
ji जी
haanji हाँजी
naya नया
nayi नई नयी
naye नए नये
kai कई
pani पानी
chai चाय
doodh दूध
roti रोटी
dal दाल
chawal चावल
ghar घर
kamra कमरा
gaadi गाड़ी
paisa पैसा
paise पैसे
kaam काम
naukri नौकरी
dost दोस्त
pata पता
pyaar प्यार
dil दिल
din दिन
dinon दिनों
baad बाद
gaon गाँव
pehchan पहचान
jagah जगह
tarah तरह
wajah वजह
"""

# Hindi words that sound like an English word, or like an acronym said letter by letter (सीटी,
# a whistle, is how CT is said): never looked up as English. Spelled by HINDI when it lists them
# (आई aayi), else by rule.
NEVER_ENGLISH = (
    "बस", "लेट", "सर", "पास", "सेल", "पे", "सो", "इन", "आई", "द", "ए", "बार", "काल", "ओला",
    "मेल", "कट", "की", "चीज़", "वन", "हाय", "आर", "टी", "बीच", "जी", "मी", "वी", "नो",
    "रोल", "सील", "मिल", "चल", "गन", "दिन", "सन", "जिंस", "सीटी",
)


def hindi_table(fold: Callable[[str], str]) -> dict[str, str]:
    """Folded Devanagari spelling -> Roman spelling. The first line that names a spelling wins."""
    table: dict[str, str] = {}
    for line in HINDI.strip().splitlines():
        roman, *spellings = line.split()
        for spelling in spellings:
            table.setdefault(fold(spelling), roman)
    return table
