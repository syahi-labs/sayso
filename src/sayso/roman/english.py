"""English words Whisper writes in Devanagari when it hears them inside Hindi, back in English.

Under a forced `hi`, Whisper often writes an English word the way it sounds: मीटिंग, ऑफिस, फोन.
With Hindi words in Roman script those should read meeting, office, phone, as anyone types them.
This table is the whole method: no model, no guessing. A word is turned back into English only
when its Devanagari spelling (after `convert.fold`) is listed here exactly, or is one of the
regular forms built from a listed spelling (`english_table`):

- a long vowel for a short one and back (मीटिंग, मिटिंग; कंप्यूटर, कंप्युटर), ै for े (मैसेज,
  मेसेज), and कॉन for कन and back at the start (कंटेंट, कॉन्टेंट), only in words of at least
  MIN_VARIANT_UNITS letters, where they cannot turn into a Hindi word;
- for a word marked with a + after its English spelling (a noun people count), its plurals the way
  they are said: मीटिंग्स, फाइलें, फाइलों (meetings, files), पार्टीज़, डेज़ (parties, days), and
  क्लासेस, क्लासेज़ (classes) when the plural adds a syllable (the word ends in s, x, z, ch, sh,
  ce, ge, se or ze). An acronym marked + takes an s: ओटीपीज़ is OTPs. One that ends in the letter
  A takes only ज़, because ए with स is एस, the letter S: सीएज़ is CAs, and सीएस is how CS is said.

A built form is dropped when it is a listed spelling of another word or when two words build it,
and a spelling that is a Hindi word of `words.py` (`HINDI` or `NEVER_ENGLISH`) is never added: बस
is "bas", just. The words that belong here are the ones that only exist in English, or that every
Hinglish chat writes in English: everyday English words, the months and the days of the week,
places, and widely known public apps and products people dictate, which then come back spelled the
usual way. Never the name of a client, a partner, a private company or a person (CONTRIBUTING.md).

One line per word: the English spelling, then the Devanagari spellings Whisper writes for it. The
English spelling is one word of ASCII letters, in the case it is written in (OTP, Monday,
December), British and Indian spelling where the two differ (colour, centre, kilometre). A name
that is also an everyday English word is written by the sense people dictate. When they often
dictate the everyday sense, Sayso cannot tell which one is meant, so the line gives the everyday
word, in lower case; otherwise the name keeps its own spelling. `EVERYDAY_SENSE` and `NAME_SENSE`
record each of these decisions, and a test holds the lines to them.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Callable

ENGLISH = """
# work and office
meeting+ मीटिंग मिटिंग
meetings मीटिंग्स
office+ ऑफिस ऑफ़िस आफिस
project+ प्रोजेक्ट प्रॉजेक्ट
report+ रिपोर्ट
experience+ एक्सपीरियंस एक्सपीरियन्स
difference+ डिफरेंस डिफ़रेंस डिफरेन्स
licence+ लाइसेंस लाइसेन्स
response+ रिस्पॉन्स रिस्पांस रेस्पॉन्स
performance परफॉर्मेंस परफ़ॉर्मेंस परफॉरमेंस
attendance अटेंडेंस
quarter+ क्वार्टर
client+ क्लाइंट क्लाइन्ट
manager+ मैनेजर
boss+ बॉस
team+ टीम
deadline+ डेडलाइन
presentation+ प्रेजेंटेशन प्रेज़ेंटेशन प्रजेंटेशन प्रेसेंटेशन
email+ ईमेल इमेल
emails ईमेल्स
call+ कॉल
phone+ फोन फ़ोन
message+ मैसेज मेसेज
file+ फाइल फ़ाइल
folder+ फोल्डर फ़ोल्डर
document+ डॉक्यूमेंट डाक्यूमेंट डॉक्युमेंट
documents डॉक्यूमेंट्स
data डेटा डाटा
update+ अपडेट
updates अपडेट्स
invoice+ इनवॉइस इन्वॉइस इनवॉयस इनवाइस इन्वाइस
payment+ पेमेंट
salary+ सैलरी
budget+ बजट
approve अप्रूव
approval+ अप्रूवल
approved अप्रूव्ड
leave+ लीव
holiday+ हॉलिडे
interview+ इंटरव्यू
job+ जॉब
company+ कंपनी कम्पनी
target+ टारगेट
sales सेल्स
marketing मार्केटिंग
account+ अकाउंट अकॉउंट एकाउंट अकाउन्ट
accounts अकाउंट्स
finance फाइनेंस फ़ाइनेंस
review+ रिव्यू
feedback फीडबैक फ़ीडबैक
schedule+ शेड्यूल शैड्यूल शेड्युल
plan+ प्लान प्लैन
planning प्लानिंग
task+ टास्क
work वर्क
desk+ डेस्क
staff स्टाफ
contract+ कॉन्ट्रैक्ट कॉन्ट्रेक्ट कांट्रैक्ट
agreement+ एग्रीमेंट
proposal+ प्रपोज़ल प्रपोजल प्रोपोज़ल
quotation+ कोटेशन
order+ ऑर्डर आर्डर ऑडर
delivery+ डिलीवरी डिलिवरी
customer+ कस्टमर
vendor+ वेंडर
supplier+ सप्लायर
stock+ स्टॉक
product+ प्रोडक्ट प्रॉडक्ट
service+ सर्विस
support सपोर्ट
issue+ इशू इश्यू
problem+ प्रॉब्लम प्रोब्लम प्राब्लम
solution+ सॉल्यूशन सोल्यूशन
idea+ आइडिया
point+ पॉइंट पॉइन्ट प्वाइंट
list+ लिस्ट
sheet+ शीट
slide+ स्लाइड
slides स्लाइड्स
draft+ ड्राफ्ट
final+ फाइनल फ़ाइनल
version+ वर्जन वर्ज़न
copy+ कॉपी
print+ प्रिंट
printout+ प्रिंटआउट
printer+ प्रिंटर
scan+ स्कैन
scanner+ स्कैनर
signature+ सिग्नेचर
sign साइन
form+ फॉर्म फ़ॉर्म फार्म
submit सबमिट
confirm कन्फर्म कंफर्म कन्फ़र्म
confirmation+ कन्फर्मेशन कंफर्मेशन
cancel कैंसल कैंसिल कैन्सल
cancelled कैंसल्ड
postpone पोस्टपोन
prepone प्रीपोन
reschedule रीशेड्यूल
join जॉइन ज्वाइन जॉइन
joining जॉइनिंग ज्वाइनिंग
link+ लिंक
share+ शेयर
forward फॉरवर्ड
reply+ रिप्लाई
send सेंड
check चेक
attach अटैच
attachment+ अटैचमेंट
download+ डाउनलोड
upload अपलोड
login लॉगिन लॉगइन
logout लॉगआउट
password+ पासवर्ड
username+ यूज़रनेम यूजरनेम
user+ यूज़र यूजर
use यूज़
reset रीसेट
setting+ सेटिंग
settings सेटिंग्स
app+ ऐप एप
apps ऐप्स
website+ वेबसाइट
site+ साइट
page+ पेज
online ऑनलाइन
offline ऑफलाइन
internet इंटरनेट
network+ नेटवर्क
WiFi वाईफाई वाईफ़ाई
laptop+ लैपटॉप लेपटॉप
computer+ कंप्यूटर कम्प्यूटर
mobile+ मोबाइल
charger+ चार्जर
charge+ चार्ज
charging चार्जिंग
battery+ बैटरी
screen+ स्क्रीन
keyboard+ कीबोर्ड
mouse माउस
system+ सिस्टम
software सॉफ्टवेयर सॉफ़्टवेयर
hardware हार्डवेयर
server+ सर्वर
code+ कोड
bug+ बग
test+ टेस्ट
testing टेस्टिंग
error+ एरर
virus+ वायरस
backup+ बैकअप
storage स्टोरेज
memory+ मेमोरी
camera+ कैमरा
photo+ फोटो फ़ोटो
photos फोटोज़ फोटोस
video+ वीडियो विडियो
videos वीडियोज़ वीडियोस
audio ऑडियो
recording+ रिकॉर्डिंग रिकार्डिंग
record+ रिकॉर्ड रिकार्ड
voice+ वॉइस वॉयस
volume वॉल्यूम
speaker+ स्पीकर
headphones हेडफोन्स हेडफ़ोन्स
headphone हेडफोन हेडफ़ोन
earphones ईयरफोन्स
earphone ईयरफोन
Bluetooth ब्लूटूथ
fan+ फैन
light+ लाइट
switch+ स्विच
button+ बटन
remote+ रिमोट
cable+ केबल
plug+ प्लग
wire+ वायर
signal+ सिग्नल
range रेंज
tower+ टावर
SIM+ सिम
recharge+ रिचार्ज
# apps and brands
WhatsApp व्हाट्सएप व्हाट्सऐप वॉट्सऐप व्हॉट्सऐप वाट्सएप व्हाट्सअप व्हाट्सप
Google गूगल
YouTube यूट्यूब
Instagram इंस्टाग्राम इन्स्टाग्राम
Facebook फेसबुक फ़ेसबुक
Twitter ट्विटर
LinkedIn लिंक्डइन लिंकडइन
Gmail जीमेल
zoom ज़ूम
Netflix नेटफ्लिक्स
Amazon अमेज़न अमेज़ॉन
Flipkart फ्लिपकार्ट
Paytm पेटीएम
PhonePe फोनपे
Uber उबर
Swiggy स्विगी
Zomato ज़ोमैटो ज़ोमाटो
iPhone आईफोन आईफ़ोन
Android एंड्रॉयड एंड्रॉइड
Excel एक्सेल
PowerPoint पावरपॉइंट
Chrome क्रोम
Telegram टेलीग्राम
Spotify स्पॉटिफाई
# travel
ticket+ टिकट टिकिट
tickets टिकट्स
station+ स्टेशन
train+ ट्रेन
flight+ फ्लाइट फ़्लाइट
airport+ एयरपोर्ट
cab+ कैब
taxi+ टैक्सी
auto+ ऑटो
metro मेट्रो
car+ कार
bike+ बाइक
scooty स्कूटी
scooter+ स्कूटर
driver+ ड्राइवर
traffic ट्रैफिक ट्रैफ़िक
road+ रोड
highway+ हाईवे
parking पार्किंग
petrol पेट्रोल
diesel डीज़ल
booking+ बुकिंग
book+ बुक
seat+ सीट
window+ विंडो
platform+ प्लेटफॉर्म प्लेटफार्म प्लेटफ़ॉर्म
hotel+ होटल
room+ रूम
checkout चेकआउट
trip+ ट्रिप
tour+ टूर
passport+ पासपोर्ट
visa+ वीज़ा
luggage लगेज
bag+ बैग
location+ लोकेशन
address+ एड्रेस
map+ मैप
time+ टाइम
delay+ डिले
gate+ गेट
lift+ लिफ्ट लिफ़्ट
# money
bank+ बैंक
balance बैलेंस
transfer+ ट्रांसफर ट्रान्सफर ट्रांसफ़र
cash कैश
card+ कार्ड
credit क्रेडिट
debit डेबिट
loan+ लोन
interest इंटरेस्ट
rate+ रेट
tax+ टैक्स
bill+ बिल
bills बिल्स
refund+ रिफंड रिफ़ंड
discount+ डिस्काउंट
offer+ ऑफर ऑफ़र
price+ प्राइस
cost+ कॉस्ट
fees फीस फ़ीस
fee फी
amount+ अमाउंट
total टोटल
investment+ इन्वेस्टमेंट इनवेस्टमेंट
insurance इंश्योरेंस इन्श्योरेंस इंशोरेंस
policy+ पॉलिसी
premium प्रीमियम
market+ मार्केट
wallet+ वॉलेट
pin+ पिन
# health
doctor+ डॉक्टर डाक्टर डॉक्टर
hospital+ हॉस्पिटल
clinic+ क्लिनिक
medicine+ मेडिसिन
tablet+ टैबलेट टेबलेट
tablets टैबलेट्स
checkup+ चेकअप
fever फीवर
sugar शुगर
injection+ इंजेक्शन
operation+ ऑपरेशन
nurse+ नर्स
patient+ पेशेंट
appointment+ अपॉइंटमेंट अपॉइन्टमेंट अपॉइंटमेन्ट
ambulance+ एंबुलेंस एम्बुलेंस
emergency इमरजेंसी इमर्जेंसी
thermometer+ थर्मामीटर
mask+ मास्क
sanitizer+ सैनिटाइज़र
vaccine+ वैक्सीन
dose+ डोज़
covid कोविड
corona कोरोना
blood ब्लड
pressure प्रेशर
diet डाइट
gym+ जिम
exercise+ एक्सरसाइज़ एक्सरसाइस
yoga योगा
walk+ वॉक
pharmacy फार्मेसी फ़ार्मेसी
prescription+ प्रिस्क्रिप्शन
allergy+ एलर्जी
infection+ इन्फेक्शन इंफेक्शन
# education
school+ स्कूल
college+ कॉलेज कालेज
class+ क्लास
teacher+ टीचर
student+ स्टूडेंट
students स्टूडेंट्स
exam+ एग्ज़ाम एग्जाम
exams एग्ज़ाम्स
result+ रिजल्ट रिज़ल्ट
marks मार्क्स
homework होमवर्क
assignment+ असाइनमेंट
tuition ट्यूशन
coaching कोचिंग
university+ यूनिवर्सिटी
degree+ डिग्री
course+ कोर्स
subject+ सब्जेक्ट सब्जैक्ट
maths मैथ्स
science साइंस
English इंग्लिश
lab+ लैब
library+ लाइब्रेरी
notebook+ नोटबुक
pen+ पेन
pencil+ पेंसिल
uniform+ यूनिफॉर्म
principal प्रिंसिपल
admission एडमिशन
semester+ सेमेस्टर
lecture+ लेक्चर
notes नोट्स
syllabus सिलेबस
paper+ पेपर
practice प्रैक्टिस प्रेक्टिस
study स्टडी
hostel+ हॉस्टल
# home
kitchen+ किचन
bathroom+ बाथरूम
fridge+ फ्रिज
cooler+ कूलर
geyser+ गीज़र
gas गैस
cylinder+ सिलेंडर
table+ टेबल
chair+ चेयर
sofa+ सोफा सोफ़ा
bed+ बेड
lock+ लॉक
plate+ प्लेट
glass+ ग्लास
cup+ कप
shampoo शैम्पू
brush+ ब्रश
cream+ क्रीम
powder पाउडर
machine+ मशीन
rent रेंट
flat+ फ्लैट
society+ सोसाइटी
building+ बिल्डिंग
floor+ फ्लोर
garden+ गार्डन
park+ पार्क
mall+ मॉल
shop+ शॉप
shopping शॉपिंग
parcel+ पार्सल
courier+ कूरियर कुरियर
packet+ पैकेट
box+ बॉक्स
dress+ ड्रेस
shirt+ शर्ट
jeans जींस
shoes शूज़
size+ साइज़
colour+ कलर
# food
pizza+ पिज़्ज़ा पिज्जा पिज़्ज़ा
burger+ बर्गर
sandwich+ सैंडविच
coffee कॉफी कॉफ़ी
juice जूस
cake+ केक
chocolate+ चॉकलेट
icecream आइसक्रीम
biscuit+ बिस्किट बिस्कुट
bread ब्रेड
butter बटर
sauce+ सॉस
pasta पास्ता
noodles नूडल्स
Maggi मैगी
restaurant+ रेस्टोरेंट रेस्टोरेन्ट रेस्टॉरेंट
menu+ मेन्यू मेनू
dinner डिनर
lunch लंच
breakfast ब्रेकफास्ट
snacks स्नैक्स
party+ पार्टी
# people and greetings
hello हेलो हैलो हलो हालो अलो
bye बाय
thanks थैंक्स
thank थैंक
thanku थैंक्यू थैंकयू
you यू
sorry सॉरी
please प्लीज़
welcome वेलकम
okay ओके
good गुड
morning मॉर्निंग
night नाइट
evening इवनिंग
afternoon आफ्टरनून
happy हैप्पी
birthday+ बर्थडे
anniversary+ एनिवर्सरी
congratulations कांग्रेचुलेशंस कॉन्ग्रैचुलेशन्स कॉन्ग्रेचुलेशन्स
best बेस्ट
wishes विशेज़ विशेस
love लव
miss मिस
dear डियर
friend+ फ्रेंड
friends फ्रेंड्स
family+ फैमिली फ़ैमिली
cousin+ कज़िन
uncle+ अंकल
aunty+ आंटी
madam मैडम
maam मैम
bro ब्रो
guys गाइज़
baby+ बेबी
boy+ बॉय
girl+ गर्ल
function+ फंक्शन
marriage+ मैरिज
wedding+ वेडिंग
guest+ गेस्ट
neighbour+ नेबर
# time
minute+ मिनट मिनिट
minutes मिनट्स
second+ सेकंड सेकेंड
seconds सेकंड्स
hour+ आवर
hours आवर्स
week+ वीक
weekend+ वीकेंड
month+ मंथ
year+ ईयर
date+ डेट
daily डेली
Sunday संडे
Monday मंडे
Tuesday ट्यूज़डे ट्यूसडे
Wednesday वेडनेसडे वेन्सडे वेडनसडे
Thursday थर्सडे
Friday फ्राइडे फ़्राइडे
Saturday सैटरडे सेटरडे
January जनवरी
February फरवरी फ़रवरी
March मार्च
April अप्रैल अप्रेल
May मई
June जून
July जुलाई
August अगस्त
September सितंबर सेप्टेंबर सितम्बर
October अक्टूबर अक्तूबर ऑक्टोबर
November नवंबर नवम्बर नोवेंबर
December दिसंबर दिसम्बर डिसेंबर
# describing
busy बिज़ी
free फ्री फ़्री
urgent अर्जेंट
important इंपॉर्टेंट इम्पॉर्टेंट इंपोर्टेंट
fast फास्ट फ़ास्ट
slow स्लो
easy ईज़ी
simple सिंपल सिम्पल
perfect परफेक्ट परफ़ेक्ट
super सुपर
nice नाइस
cool कूल
great ग्रेट
awesome ऑसम
worst वर्स्ट
normal नॉर्मल नार्मल
serious सीरियस
tension टेंशन
stress स्ट्रेस
boring बोरिंग
bore बोर
tired टायर्ड
ready रेडी
done डन
sure श्योर
actually एक्चुअली
basically बेसिकली
really रियली
exactly एग्ज़ैक्टली एग्जैक्टली
obviously ऑब्वियसली
seriously सीरियसली
totally टोटली
already ऑलरेडी
maybe मेबी
anyway एनीवे
finally फाइनली
literally लिटरली
definitely डेफिनेटली डेफ़िनिटली
correct करेक्ट
wrong रॉन्ग
right राइट
left लेफ्ट
full फुल
half हाफ
double डबल
single सिंगल
extra एक्स्ट्रा
special स्पेशल
different डिफरेंट डिफ़रेंट
same सेम
new न्यू
old ओल्ड
latest लेटेस्ट
last लास्ट
next नेक्स्ट
first फर्स्ट फ़र्स्ट
personal पर्सनल
private प्राइवेट
public पब्लिक
official ऑफिशियल
general जनरल
minimum मिनिमम
maximum मैक्सिमम
available अवेलेबल
possible पॉसिबल
safe सेफ
fit फिट
smart स्मार्ट
strong स्ट्रॉन्ग
# doing
delete डिलीट
edit एडिट
save सेव
paste पेस्ट
install इंस्टॉल इंस्टाल
uninstall अनइंस्टॉल
restart रीस्टार्ट
start स्टार्ट
stop स्टॉप
open ओपन
close क्लोज़
apply अप्लाई
select सेलेक्ट सिलेक्ट
reject रिजेक्ट
accept एक्सेप्ट
manage मैनेज
handle हैंडल
adjust एडजस्ट
settle सेटल
fix फिक्स
repair रिपेयर
try ट्राई
wait वेट
enjoy एंजॉय एन्जॉय
like+ लाइक
follow फॉलो
subscribe सब्सक्राइब
subscription+ सब्सक्रिप्शन
comment+ कमेंट
post+ पोस्ट
tag+ टैग
block ब्लॉक
mute म्यूट
unmute अनम्यूट
track ट्रैक
decide डिसाइड
discuss डिस्कस
explain एक्सप्लेन
inform इन्फॉर्म इनफॉर्म
remind रिमाइंड
request+ रिक्वेस्ट
contact+ कॉन्टैक्ट कांटेक्ट
connect कनेक्ट
deposit+ डिपॉज़िट
withdraw विड्रॉ
return+ रिटर्न
exchange एक्सचेंज
replace रिप्लेस
deliver डिलीवर
pack पैक
ship शिप
drive ड्राइव
pick पिक
drop ड्रॉप
shift+ शिफ्ट शिफ़्ट
move मूव
clean क्लीन
wash वॉश
cook कुक
prepare प्रिपेयर
focus फोकस फ़ोकस
dial डायल
missed मिस्ड
reach रीच
pickup पिकअप
# everything else
mood+ मूड
chance+ चांस
sense सेंस सेन्स
distance डिस्टेंस
gain+ गेन
pan पैन
luck लक
risk+ रिस्क
option+ ऑप्शन
options ऑप्शंस ऑप्शन्स
choice+ चॉइस
mistake+ मिस्टेक
matter+ मैटर
case+ केस
topic+ टॉपिक
news न्यूज़
story+ स्टोरी
game+ गेम
match+ मैच
player+ प्लेयर
cricket क्रिकेट
football फुटबॉल फ़ुटबॉल
score+ स्कोर
movie+ मूवी
film+ फिल्म फ़िल्म
series सीरीज़
episode+ एपिसोड
song+ सॉन्ग
music म्यूज़िक
dance+ डांस
show+ शो
shows शोज़
hero हीरो
heroine+ हीरोइन
actor+ एक्टर
picture+ पिक्चर
selfie+ सेल्फी सेल्फ़ी
status स्टेटस
group+ ग्रुप
chat+ चैट
notification+ नोटिफिकेशन नोटिफ़िकेशन
alarm+ अलार्म
reminder+ रिमाइंडर
calendar+ कैलेंडर कैलेन्डर
event+ इवेंट
program+ प्रोग्राम
festival+ फेस्टिवल
vacation+ वेकेशन
picnic+ पिकनिक
weather वेदर
temperature टेम्परेचर टेंपरेचर
police पुलिस
lawyer+ लॉयर
court+ कोर्ट
engineer+ इंजीनियर
engineering इंजीनियरिंग
developer+ डेवलपर
designer+ डिज़ाइनर
design+ डिज़ाइन
startup+ स्टार्टअप
business+ बिज़नेस बिजनेस
partner+ पार्टनर
owner+ ओनर
member+ मेंबर मेम्बर
leader+ लीडर
captain+ कैप्टन
sports स्पोर्ट्स
level+ लेवल
line+ लाइन
number+ नंबर नम्बर
percent परसेंट पर्सेंट
hundred+ हंड्रेड
thousand+ थाउज़ेंड
million+ मिलियन
kilometre+ किलोमीटर
metre+ मीटर
kilo+ किलो
litre+ लीटर
inch+ इंच
feet फीट
India इंडिया
Indian इंडियन
America अमेरिका
London लंदन
Dubai दुबई
Delhi दिल्ली देहली
Mumbai मुंबई मुम्बई
Bangalore बैंगलोर बेंगलोर
Bengaluru बेंगलुरु बेंगलूरु
Kolkata कोलकाता
Chennai चेन्नई
Hyderabad हैदराबाद
Pune पुणे
Ahmedabad अहमदाबाद
Jaipur जयपुर
Lucknow लखनऊ
Chandigarh चंडीगढ़
Noida नोएडा
Gurgaon गुड़गांव
Gurugram गुरुग्राम
Goa गोवा
Shimla शिमला
Manali मनाली
Kerala केरल केरला
Punjab पंजाब
Bihar बिहार
Rajasthan राजस्थान
Gujarat गुजरात
Maharashtra महाराष्ट्र
Kashmir कश्मीर
# more work words
conference+ कॉन्फ्रेंस कांफ्रेंस कॉन्फ़्रेंस
screenshot+ स्क्रीनशॉट
demo+ डेमो
appraisal+ अप्रेज़ल अप्रैज़ल
promotion+ प्रमोशन
increment+ इंक्रीमेंट इन्क्रीमेंट
bonus+ बोनस
resignation+ रेज़िग्नेशन रिज़िग्नेशन
resign रिज़ाइन
notice+ नोटिस
period+ पीरियड
resume+ रिज्यूमे रिज़्यूमे
letter+ लेटर
training ट्रेनिंग
workshop+ वर्कशॉप
seminar+ सेमिनार
webinar+ वेबिनार
spreadsheet+ स्प्रेडशीट
dashboard+ डैशबोर्ड
analysis एनालिसिस
research रिसर्च
survey+ सर्वे
strategy+ स्ट्रेटेजी स्ट्रैटेजी
revenue रेवेन्यू
profit+ प्रॉफिट प्रॉफ़िट प्रोफिट
loss+ लॉस
growth ग्रोथ
lead+ लीड
leads लीड्स
deal+ डील
pitch+ पिच
tender+ टेंडर
purchase+ पर्चेज़ परचेज
dispatch डिस्पैच
shipment+ शिपमेंट
inventory इन्वेंटरी इनवेंटरी
audit+ ऑडिट
legal लीगल
claim+ क्लेम
expense+ एक्सपेंस
expenses एक्सपेंसेस
travel ट्रैवल
process+ प्रोसेस प्रोसेस
handover हैंडओवर
release+ रिलीज़
feature+ फीचर फ़ीचर
sprint+ स्प्रिंट
milestone+ माइलस्टोन
followup+ फॉलोअप
complaint+ कंप्लेंट कम्प्लेंट
helpline+ हेल्पलाइन
maintenance मेंटेनेंस मेंटेनेन्स
security सिक्योरिटी सिक्यूरिटी
guard+ गार्ड
watchman वॉचमैन
plumber+ प्लंबर
electrician+ इलेक्ट्रीशियन इलेक्ट्रिशियन
carpenter+ कारपेंटर
painter+ पेंटर
servicing सर्विसिंग
warranty वारंटी वॉरंटी
guarantee गारंटी
replacement+ रिप्लेसमेंट
model+ मॉडल
brand+ ब्रांड
showroom+ शोरूम
dealer+ डीलर
electricity इलेक्ट्रिसिटी
package+ पैकेज
tracking ट्रैकिंग
quality क्वालिटी
rating+ रेटिंग
star+ स्टार
item+ आइटम
items आइटम्स
tip+ टिप
waiter+ वेटर
chef+ शेफ
recipe+ रेसिपी
dish+ डिश
chips चिप्स
soup सूप
salad+ सलाद सैलेड
jam जैम
veg वेज
chicken चिकन
mutton मटन
fish फिश
egg+ एग
fries फ्राइज़
momos मोमोज़ मोमो
dessert+ डेज़र्ट
sweets स्वीट्स
coupon+ कूपन
cashback कैशबैक
cart+ कार्ट
waiting वेटिंग
sleeper स्लीपर
coach+ कोच
berth+ बर्थ
boarding बोर्डिंग
terminal+ टर्मिनल
reception रिसेप्शन
landmark+ लैंडमार्क
guide+ गाइड
local लोकल
toll+ टोल
surprise+ सरप्राइज़
gift+ गिफ्ट गिफ़्ट
decoration+ डेकोरेशन
reel+ रील
reels रील्स
content कंटेंट
channel+ चैनल
live लाइव
theatre+ थिएटर थियेटर
cafe+ कैफे कैफ़े
health हेल्थ
fitness फिटनेस
diabetes डायबिटीज़
thyroid थायरॉइड
cholesterol कोलेस्ट्रॉल
heart+ हार्ट
kidney+ किडनी
liver लिवर
skin स्किन
hair हेयर
dentist+ डेंटिस्ट
sample+ सैंपल
surgery+ सर्जरी
ward+ वार्ड
discharge डिस्चार्ज
medical मेडिकल
store+ स्टोर
chemist+ केमिस्ट
syrup+ सिरप
capsule+ कैप्सूल
cold कोल्ड
flu फ्लू
viral वायरल
rank+ रैंक
merit मेरिट
scholarship+ स्कॉलरशिप
campus+ कैंपस
placement+ प्लेसमेंट
internship+ इंटर्नशिप
professor+ प्रोफेसर प्रोफ़ेसर
board+ बोर्ड
question+ क्वेश्चन क्वेश्चन
answer+ आंसर
chapter+ चैप्टर
revision रिवीजन रिविज़न
practical+ प्रैक्टिकल
grade+ ग्रेड
percentage पर्सेंटेज परसेंटेज
batch+ बैच
section+ सेक्शन
cloud क्लाउड
crash क्रैश
hang हैंग
format+ फॉर्मेट फ़ॉर्मेट
restore रीस्टोर
verification वेरिफिकेशन वेरिफ़िकेशन
verify वेरिफाई वेरिफ़ाई
profile+ प्रोफाइल प्रोफ़ाइल
mic+ माइक
wallpaper+ वॉलपेपर
typing टाइपिंग
type+ टाइप
search सर्च
browser+ ब्राउज़र
tab+ टैब
click+ क्लिक
scroll स्क्रॉल
inbox इनबॉक्स
spam स्पैम
portal+ पोर्टल
domain+ डोमेन
admin एडमिन
coding कोडिंग
programming प्रोग्रामिंग
python पाइथन
Java जावा
language+ लैंग्वेज
robot+ रोबोट
ChatGPT चैटजीपीटी
smartphone+ स्मार्टफोन
hotspot हॉटस्पॉट
IndiGo इंडिगो
receive रिसीव
upgrade अपग्रेड
renew रिन्यू
expire एक्सपायर
expired एक्सपायर्ड
activate एक्टिवेट
register रजिस्टर
registration रजिस्ट्रेशन
arrange अरेंज
carry कैरी
present प्रेजेंट प्रेज़ेंट
improve इम्प्रूव इंप्रूव
suggest सजेस्ट
recommend रिकमेंड
avoid अवॉइड
ignore इग्नोर
disturb डिस्टर्ब
panic पैनिक
relax रिलैक्स
chill चिल
celebrate सेलिब्रेट
invite इनवाइट इन्वाइट
attend अटेंड
repeat रिपीट
change+ चेंज
choose चूज़
set सेट
setup सेटअप
hold होल्ड
help हेल्प
feel फील
mind माइंड
care केयर
worry वरी
spend स्पेंड
waste वेस्ट
invest इन्वेस्ट
fine फाइन फ़ाइन
fresh फ्रेश
hot हॉट
dirty डर्टी
healthy हेल्दी
tasty टेस्टी
spicy स्पाइसी
sweet स्वीट
cute क्यूट
handsome हैंडसम
beautiful ब्यूटीफुल
funny फनी
interesting इंटरेस्टिंग
amazing अमेज़िंग
bad बैड
better बेटर
high हाई
small स्मॉल
medium मीडियम
short शॉर्ट
long लॉन्ग
heavy हेवी
soft सॉफ्ट
hard हार्ड
tough टफ
off ऑफ
on ऑन
senior+ सीनियर
junior+ जूनियर
fresher+ फ्रेशर
professional+ प्रोफेशनल
casual कैज़ुअल
formal फॉर्मल
international इंटरनेशनल
national नेशनल
digital डिजिटल
manual मैनुअल
automatic ऑटोमैटिक
basic बेसिक
advance एडवांस
unlimited अनलिमिटेड
main मेन
side साइड
back बैक
front फ्रंट
top टॉप
centre सेंटर सेन्टर
corner+ कॉर्नर
straight स्ट्रेट
round+ राउंड
wow वाओ
yes यस
cheers चीयर्स
congrats कॉन्ग्रेट्स
# office supplies and equipment
photocopy+ फोटोकॉपी
xerox ज़ेरॉक्स जेरोक्स
ink इंक
cartridge+ कार्ट्रिज
stapler+ स्टेपलर
clip+ क्लिप
marker+ मार्कर
whiteboard+ व्हाइटबोर्ड
projector+ प्रोजेक्टर
desktop+ डेस्कटॉप
monitor+ मॉनिटर
adapter+ एडाप्टर अडैप्टर
extension+ एक्सटेंशन
socket+ सॉकेट
power पावर
inverter+ इन्वर्टर इनवर्टर
generator+ जनरेटर
pantry पैंट्री
canteen+ कैंटीन
lobby लॉबी
cabin+ केबिन
access एक्सेस
agenda एजेंडा
investor+ इन्वेस्टर
funding फंडिंग
pricing प्राइसिंग
estimate+ एस्टीमेट
timeline+ टाइमलाइन
launch लॉन्च
launched लॉन्च्ड
launching लॉन्चिंग
bond+ बॉन्ड
deploy डिप्लॉय
down डाउन
priority+ प्रायोरिटी
standup+ स्टैंडअप
stamp+ स्टांप स्टैंप
letterhead लेटरहेड
speed स्पीड
# home and kitchen
boutique+ बुटीक
tyre+ टायर
puncture पंक्चर पंचर
mixer+ मिक्सर
grinder+ ग्राइंडर
microwave माइक्रोवेव
oven+ ओवन
toaster+ टोस्टर
bulb+ बल्ब
tubelight+ ट्यूबलाइट
router+ राउटर
tank+ टैंक
motor+ मोटर
pipe+ पाइप
paint पेंट
carpet+ कारपेट
blanket+ ब्लैंकेट
mattress+ मैट्रेस
cupboard+ कबर्ड
drawer+ ड्रॉअर
shelf शेल्फ
mirror+ मिरर
toilet+ टॉयलेट
washroom+ वॉशरूम
balcony+ बालकनी
terrace+ टेरेस
garage+ गैराज
broker+ ब्रोकर
tenant+ टेनेंट
packers पैकर्स
ketchup केचप
wrap रैप
coke कोक
Pepsi पेप्सी
drink+ ड्रिंक
tiffin+ टिफिन
flask+ फ्लास्क
spoon+ स्पून
fork+ फोर्क
bowl+ बाउल
mug+ मग
buffet बुफे
starter+ स्टार्टर
ice आइस
# people
daddy डैडी
Dr डॉ
Mr मिस्टर
Mrs मिसेज़ मिसेस
mom मॉम
dad डैड
sister+ सिस्टर
brother+ ब्रदर
husband+ हस्बैंड हसबैंड
wife वाइफ
boyfriend+ बॉयफ्रेंड
girlfriend+ गर्लफ्रेंड
colleague+ कलीग
engagement इंगेजमेंट एंगेजमेंट
invitation+ इनविटेशन इन्विटेशन
suit+ सूट
makeup मेकअप
parlour पार्लर
salon सैलून
haircut हेयरकट
photographer+ फोटोग्राफर
album+ एल्बम
playlist+ प्लेलिस्ट
concert+ कॉन्सर्ट
season+ सीज़न
trailer+ ट्रेलर
# sport and outings
wicket+ विकेट
over+ ओवर
run+ रन
boundary+ बाउंड्री
six+ सिक्स
out आउट
semi सेमी
trophy+ ट्रॉफी
win विन
badminton बैडमिंटन
tennis टेनिस
chess चेस
jogging जॉगिंग
running रनिंग
cycle+ साइकिल
cycling साइकिलिंग
swimming स्विमिंग
trek+ ट्रेक
resort+ रिसॉर्ट
camping कैंपिंग
view+ व्यू
sunset+ सनसेट
rain रेन
heater+ हीटर
jacket+ जैकेट
sweater+ स्वेटर
raincoat+ रेनकोट
socks सॉक्स
watch+ वॉच
purse+ पर्स
goggles गॉगल्स
cap+ कैप
belt+ बेल्ट
tie+ टाई
pant+ पैंट
fitting फिटिंग
tailor+ टेलर
# health, more
paracetamol पैरासिटामोल पेरासिटामोल
oximeter+ ऑक्सीमीटर
inhaler+ इनहेलर
bandage+ बैंडेज
painkiller+ पेनकिलर
antibiotic+ एंटीबायोटिक
xray+ एक्सरे
insulin इंसुलिन इन्सुलिन
vitamin+ विटामिन
calcium कैल्शियम
protein प्रोटीन
ointment ऑइंटमेंट
spray स्प्रे
drops ड्रॉप्स
lens+ लेंस
prime प्राइम
# places and time
day+ डे
home होम
house+ हाउस
hall+ हॉल
city+ सिटी
town+ टाउन
state+ स्टेट
country+ कंट्री
abroad अब्रॉड
Canada कनाडा
Australia ऑस्ट्रेलिया
Singapore सिंगापुर
circle+ सर्कल
colony+ कॉलोनी
sector+ सेक्टर
phase+ फेज़
slot+ स्लॉट
timing+ टाइमिंग
overtime ओवरटाइम
today टुडे
tomorrow टुमॉरो
tonight टुनाइट
# more describing and doing
sad सैड
angry एंग्री
upset अपसेट
excited एक्साइटेड
nervous नर्वस
sick सिक
early अर्ली
quick क्विक
difficult डिफिकल्ट
complex कॉम्प्लेक्स
confused कन्फ्यूज़्ड कंफ्यूज़्ड
confuse कन्फ्यूज़ कंफ्यूज़
impossible इम्पॉसिबल इंपॉसिबल
risky रिस्की
dangerous डेंजरस
expensive एक्सपेंसिव
cheap चीप
costly कॉस्टली
empty एम्प्टी
closed क्लोज़्ड
pending पेंडिंग
complete कम्प्लीट कंप्लीट
intelligent इंटेलिजेंट
stupid स्टूपिड
crazy क्रेज़ी
mad मैड
lucky लकी
common कॉमन
rare रेयर
regular रेगुलर
weekly वीकली
monthly मंथली
yearly ईयरली
annual एनुअल
big बिग
large लार्ज
warm वार्म
fat फैट
thin थिन
tall टॉल
pretty प्रिटी
rich रिच
poor पुअर
famous फेमस
popular पॉपुलर
foreign फॉरेन
wireless वायरलेस
text+ टेक्स्ट
ping पिंग
pause पॉज़
play प्ले
iron आयरन
bake बेक
fry फ्राई
boil बॉयल
heat हीट
freeze फ्रीज़
disconnect डिस्कनेक्ट
complain कंप्लेन कम्प्लेन
hate हेट
revise रिवाइज़
clear क्लियर
fail फेल
sanction सैंक्शन
promote प्रमोट
lease लीज़
afford अफोर्ड
calculate कैलकुलेट
count काउंट
measure मेज़र
fill फिल
honestly ऑनेस्टली
probably प्रॉबब्ली प्रोबेबली
otherwise अदरवाइज़
especially स्पेशली
generally जनरली
usually यूज़ुअली
normally नॉर्मली
suddenly सडनली
properly प्रॉपरली
directly डायरेक्टली
immediately इमीडिएटली
slowly स्लोली
quickly क्विकली
fully फुली
completely कम्प्लीटली कंप्लीटली
almost ऑलमोस्ट
only ओनली
also ऑल्सो
just जस्ट
very वेरी
now नाउ
from फ्रॉम फ्रोम
will विल
"""

# Names on the list that are also everyday English words (CONTRIBUTING.md). The sense people
# dictate decides how a line writes one. When the everyday sense is often dictated, Sayso cannot
# tell which one is meant, so the line gives the everyday word, in lower case (EVERYDAY_SENSE).
# When Hinglish dictation nearly always means the name, the line keeps the name's own spelling
# (NAME_SENSE). The plural of window is the everyday word too: it is built from window, and no
# line gives it a capital. A test holds every line here to its decision.
EVERYDAY_SENSE = ("coke", "python", "zoom")
NAME_SENSE = ("Android", "Chrome", "Excel", "Google", "IndiGo", "Telegram", "Twitter")

# English words that the speech model often writes the way they sound when somebody says nothing
# else: a dictation whose only Devanagari word is one of these is an English one, also where Hindi
# words stay in Devanagari (`convert.to_english`). Words of the list above, and only words that
# were seen in real recordings: a loan word on its own (स्कूल) is Hindi text as well.
SAID_ALONE = frozenset({"hello"})

# Acronyms said letter by letter. Their Devanagari spellings are built from the letter names in
# _LETTER_NAMES, so OTP is looked up as ओटीपी. Only acronyms of two letters or more; a + marks one
# that takes a plural (OTPs). An acronym whose letters spell a Hindi word is never built
# (`_acronym_lines`): CT would be सीटी, a whistle, so it is not on the list.
ACRONYMS = (
    "AC+", "AI", "API+", "ASAP", "ATM+", "BA", "BP", "BPO+", "CA+", "CBSE", "CEO+", "CM+", "COD",
    "CS", "CV+", "DJ+", "DM+", "DP+", "ECG+", "EMI+", "ENT", "EOD", "EV+", "FAQ+", "FD+", "FM",
    "GB+", "GPS", "GST", "HD", "HR", "ICU", "ID+", "IIM+", "IIT+", "IPL", "IPO+", "IT", "ITR+",
    "KB+", "KYC", "LED+", "LPG", "MA", "MB+", "MBA+", "MLA+", "MNC+", "MP+", "MRI+", "NGO+", "NRI+",
    "OPD", "OTP+", "OTT", "PDF+", "PF", "PG+", "PM", "PNR+", "PPT+", "PR", "QA", "QR", "RBI",
    "SIP+", "SMS", "SUV+", "TB", "TDS", "TV+", "UI", "UK", "UPI", "UPS", "UPSC", "URL+", "USA",
    "USB+", "UX", "VIP+", "VPN+",
)
_LETTER_NAMES = {
    "A": "ए", "B": "बी", "C": "सी", "D": "डी", "E": "ई", "F": "एफ", "G": "जी", "H": "एच",
    "I": "आई", "J": "जे", "K": "के", "L": "एल", "M": "एम", "N": "एन", "O": "ओ", "P": "पी",
    "Q": "क्यू", "R": "आर", "S": "एस", "T": "टी", "U": "यू", "V": "वी", "W": "डब्ल्यू",
    "X": "एक्स", "Y": "वाई", "Z": "ज़ेड",
}


def acronym_spelling(acronym: str) -> str:
    """ओटीपी for OTP: the Devanagari letter names run together, as Whisper writes them."""
    return "".join(_LETTER_NAMES[letter] for letter in acronym.rstrip("+"))


# A variant of a spelling (long for short vowel, ै for े) is made only for words at least this
# long, counted in base letters: short words are where English and Hindi spellings collide.
MIN_VARIANT_UNITS = 4
_SWAPS = {"ि": "ी", "ी": "ि", "ु": "ू", "ू": "ु"}
_CON = re.compile("कॉ?(?:ं|[नम]्)")
_CONSONANT_END = tuple(chr(c) for c in range(ord("क"), ord("ह") + 1))
# A spelling that ends in a vowel: a vowel sign (पार्टी, डे, शो) or a vowel letter (रिप्लाई, and
# in an acronym the ए of A, the ई of E, the ओ of O).
_VOWEL_END = (tuple(chr(c) for c in range(ord("ा"), ord("ौ") + 1))
              + tuple(chr(c) for c in range(ord("ऄ"), ord("औ") + 1)))
# An English word whose plural adds a syllable, said "iz": classes, boxes, matches, pages, sizes.
_HISSING_END = ("s", "x", "z", "ch", "sh", "ce", "ge", "se", "ze")
_NUKTA = "़"


def _units(word: str) -> int:
    return sum(1 for ch in word if "क" <= ch <= "ह" or "ऄ" <= ch <= "औ" or ch == "ं")


def _plural(word: str) -> str:
    """The English plural of a word marked +: OTPs, files, classes, parties."""
    if word.isupper():
        return word + "s"
    if word.endswith(("s", "x", "z", "ch", "sh")):
        return word + "es"
    if word.endswith("y") and word[-2:-1] not in "aeiou":
        return word[:-1] + "ies"
    return word + "s"


def _variants(spelling: str) -> list[str]:
    """Spellings Whisper writes for the same word (see the module docstring)."""
    out = [spelling]
    if _units(spelling) >= MIN_VARIANT_UNITS:
        for i, ch in enumerate(spelling[:-1]):
            if ch in _SWAPS:
                out.append(spelling[:i] + _SWAPS[ch] + spelling[i + 1:])
        if "ै" in spelling:
            out.append(spelling.replace("ै", "े"))
        if _CON.match(spelling):   # con- and com-, said either way
            out.append("क" + spelling[2:] if spelling[1] == "ॉ" else "कॉ" + spelling[1:])
    return out


def _plurals(spelling: str, english: str) -> list[str]:
    """The Devanagari plurals Whisper writes for a word marked +, built from one of its spellings:
    मीटिंग्स, फाइलें, फाइलों, क्लासेस, पार्टीज़ and डेज़; ओटीपीज़, पीडीएफ्स and सीएज़ for an
    acronym. A spelling that ends in a consonant or a vowel builds at least one."""
    end = spelling[:-1] if spelling.endswith(_NUKTA) else spelling
    if english.isupper():
        if end.endswith(_CONSONANT_END):
            return [spelling + "्स"]
        if english.endswith("A"):
            # The letter A is ए, and ए with स is एस, the letter S: सीए with स is सीएस, which is
            # how CS is said, so CAs is only सीएज़.
            return [spelling + "ज़"]
        if end.endswith(_VOWEL_END):
            return [spelling + "ज़", spelling + "स"]
        return []
    if end.endswith(_CONSONANT_END):
        if english.endswith(_HISSING_END):
            forms = [spelling + "ेस", spelling + "ेज़"]
        else:
            forms = [spelling + "्स"]
        if _units(spelling) >= 3:
            forms += [spelling + "ें", spelling + "ों"]
        return forms
    if end.endswith(_VOWEL_END):
        return [spelling + "ज़", spelling + "स"]
    return []


Line = tuple[str, bool, list[str]]   # English word, takes a plural, Devanagari spellings


def _lines() -> list[Line]:
    """The lines of ENGLISH."""
    out: list[Line] = []
    for line in ENGLISH.strip().splitlines():
        if line.strip() and not line.startswith("#"):
            word, *spellings = line.split()
            out.append((word.rstrip("+"), word.endswith("+"), spellings))
    return out


def _acronym_lines(fold: Callable[[str], str], hindi: set[str]) -> list[Line]:
    """ACRONYMS as lines, without an acronym whose letter names spell a Hindi word: the Hindi
    word wins, and no plural is built from it either."""
    out: list[Line] = []
    for entry in ACRONYMS:
        spelling = acronym_spelling(entry)
        if fold(spelling) not in hindi:
            out.append((entry.rstrip("+"), entry.endswith("+"), [spelling]))
    return out


def english_table(fold: Callable[[str], str]) -> dict[str, str]:
    """Folded Devanagari spelling -> English word: every listed spelling, then the variants and
    plurals built from them. A built spelling that is a listed spelling of another word, or that
    two words build, is dropped; a Hindi word of `words.py` (`HINDI` or `NEVER_ENGLISH`) is never
    a key."""
    from .words import NEVER_ENGLISH, hindi_table

    hindi = set(hindi_table(fold)) | {fold(word) for word in NEVER_ENGLISH}
    listed: dict[str, str] = {}
    built: dict[str, set[str]] = {}
    for english, countable, spellings in _lines() + _acronym_lines(fold, hindi):
        for spelling in spellings:
            spelling = unicodedata.normalize("NFC", spelling)
            listed.setdefault(fold(spelling), english)
            for variant in _variants(spelling)[1:]:
                built.setdefault(fold(variant), set()).add(english)
            if countable:
                for form in _plurals(spelling, english):
                    built.setdefault(fold(form), set()).add(_plural(english))
    table = dict(listed)
    for key, words in built.items():
        if key not in listed and len(words) == 1:
            table[key] = next(iter(words))
    return {key: word for key, word in table.items() if key not in hindi}
