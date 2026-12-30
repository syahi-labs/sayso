<div align="center">

<img src="docs/images/icon-1024.png" alt="" width="96">

# Syahi Sayso

**एक key दबाकर बोलिए। आपकी बात वहीं लिख जाती है जहाँ आप type कर रहे हैं।**<br>
हिन्दी, English और Hinglish के लिए Mac का एक free app। यह आपके Mac पर ही चलता है, किसी server पर नहीं।

[English](README.md) · हिन्दी

<picture>
  <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="docs/images/hero-still-dark.png">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/images/hero-still-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/hero-dark.gif">
  <img alt="कोई Fn key दबाकर बोलता है: um, kal ki meeting chaar baje shift kar do aur client ko mail kar dena. एक छोटी पट्टी दिखाती है कि Sayso सुन रहा है। Key छोड़ते ही पूरा वाक्य note में आ जाता है, um के बिना।" src="docs/images/hero-light.gif" width="680">
</picture>

<sub>यह एक drawing है। नीचे की काली पट्टी app की अपनी है, और note की जगह आपका कोई भी app हो सकता है।</sub>

<a href="https://github.com/syahi-labs/sayso/releases/latest"><img src="docs/images/download.png" alt="Mac के लिए Sayso download करें" width="260"></a>

M1 या उससे नए chip वाले Mac के लिए, macOS 14 या उसके बाद।

</div>

<!-- At v0.1.0: take out this comment and the last two lines of the box below. The version line stays (docs/maintainers.md, "Version bump"). -->
> अभी यह शुरुआती beta है, version 0.1.0.dev0।
>
> **पहला download अभी आया नहीं है।** तब तक इस button से एक खाली page खुलेगा।

## तीन steps में शुरू करें

1. **Download और install करें।** ऊपर वाला button दबाइए। जो page खुले, उसमें Assets के नीचे `Sayso.dmg` (करीब 68 MB) पर click कीजिए। File खोलिए और Sayso को Applications में खींच लीजिए।
2. **खोलिए, और एक बार इजाज़त दीजिए।** Apple ने Sayso को अभी जाँचा नहीं है, इसलिए पहली बार आपका Mac इसे रोकेगा। Message को Done या Cancel से बंद कीजिए, Move to Trash कभी मत दबाइए। फिर System Settings > Privacy & Security खोलिए, नीचे जाइए, **Open Anyway** दबाइए और confirm कीजिए।
3. **Guide के साथ चलिए।** Sayso तीन इजाज़तें माँगता है: Microphone, Accessibility और Input Monitoring। हर एक क्यों चाहिए, यह भी बताता है। (macOS 27.0 से 27.2 में Accessibility का नाम "Device Control and Data Access" है। macOS 27.3 से उसका नाम "System & App Protection Override" है।) फिर वह अपना speech model एक बार download करता है (574 MB), और आप वहीं बोलकर देख सकते हैं।

अब **Fn** key (Globe वाली key) दबाकर रखिए, बोलिए, और छोड़ दीजिए। Fn key नहीं है? दाईं तरफ़ वाली Option key दबाइए। Key दबाकर रखे बिना बोलना हो, तो उसे एक बार tap कीजिए, और बात पूरी होने पर फिर से tap कीजिए। Esc से recording रद्द हो जाती है।

आपके Mac पर internet नहीं है? `Sayso-offline.dmg` (करीब 609 MB) में speech model पहले से है। [हर step विस्तार से, English में](docs/install.md)

## आपको क्या मिलता है

- **जहाँ आप लिखते हैं, वहीं काम करता है:** mail, chat, notes, browser।
- **बात साफ़ करके लिखता है।** "उम्म" और "um" हट जाते हैं। English के capital अक्षर, spaces और पूर्ण विराम ठीक हो जाते हैं। आपके शब्द वही रहते हैं।
- **हिन्दी जैसे आप चाहें:** देवनागरी में, या Roman में, जैसे आप chat में लिखते हैं।
- **आपकी असली बात सुरक्षित रहती है।** Control-Command-Z दबाइए, और सफ़ाई से पहले वाले शब्द वापस आ जाते हैं।
- **नाम सीख सकता है।** नाम Dictionary में जोड़ दीजिए, तो Sayso उन्हें ज़्यादा बार सही लिखता है।
- **पुरानी बात फिर मिल जाती है।** आपने जो बोला, वह History में रहता है, आपके अपने Mac पर।

| | Sayso क्या सुनता है | क्या लिखता है |
| --- | --- | --- |
| हिन्दी | उम्म आज शाम को पानी नहीं आएगा, टंकी भर लेना | आज शाम को पानी नहीं आएगा, टंकी भर लेना। |
| Hinglish | um, कल की meeting चार बजे shift कर दो और client को mail कर देना | कल की meeting चार बजे shift कर दो और client को mail कर देना। |
| Hinglish, Roman में | um, कल की meeting चार बजे shift कर दो और client को mail कर देना | Kal ki meeting chaar baje shift kar do aur client ko mail kar dena. |
| English | um, can you send me the uh pricing sheet before lunch? i have a call at three | Can you send me the pricing sheet before lunch? I have a call at three. |

<sub>ये वाक्य बनाए हुए हैं। इनसे सिर्फ़ यह दिखता है कि सफ़ाई कैसे होती है, जब Sayso ने हर शब्द सही सुना हो।</sub>

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/history-dark.png">
  <img alt="Sayso की window में History: खोजने की जगह, और English और Hinglish में बोली गई बातों की list। हर एक के साथ Copy, Paste, Show Original और Delete।" src="docs/images/history-light.png" width="760">
</picture>

</div>

## आपकी privacy

आपकी आवाज़ आपके Mac पर ही text बनती है, और दोनों वहीं रहते हैं, जब तक आप खुद कोई server set up न करें। Microphone सिर्फ़ तब चालू होता है जब आप Sayso से लिखवाते हैं या microphone जाँचते हैं। न कोई account है, न ads, न tracking। Sayso आपका text 90 दिन और recordings 3 दिन रखता है, आपके Mac की files में। आप इन्हें मिटा सकते हैं या यह सुविधा बंद कर सकते हैं। [पूरा privacy page, English में](PRIVACY.md)

## क्या चाहिए

- M1 या उससे नए chip वाला Mac। [Intel Mac](docs/install.md#intel-macs) पर Sayso नहीं चलता।
- macOS 14 या उसके बाद।
- एक बार internet, speech model के लिए। उसके बाद Sayso बिना internet के चलता है। `Sayso-offline.dmg` में model पहले से है।

## पहले से जान लीजिए

Sayso अभी नया है। आज की बात यह है:

- कभी-कभी गलत सुनता है, खासकर नाम, और जब आसपास शोर हो। भेजने से पहले एक बार पढ़ लीजिए।
- हिन्दी देवनागरी में हो, तो कोई English शब्द भी देवनागरी में आ सकता है, जैसे meeting की जगह मीटिंग। Roman चुनने पर ऐसे कई आम शब्द वापस English में आ जाते हैं, और [Dictionary](docs/settings.md#your-dictionary-file) में जोड़े हुए कई शब्द भी।
- Sayso मानकर चलता है कि आप हिन्दी और English दोनों बोलते हैं, इसलिए English का बहुत छोटा वाक्य कभी देवनागरी में आ जाता है। अगर आप सिर्फ़ English में लिखवाते हैं, तो [Sayso को यह बता दीजिए](docs/settings.md#if-you-dictate-only-in-english)।
- सवाल के आखिर में कभी question mark की जगह पूर्ण विराम आ जाता है।
- Update के बाद हो सकता है कि आपको [Sayso को फिर से इजाज़त देनी पड़े](docs/install.md#after-an-update)।
- एक बार में दो मिनट तक बोल सकते हैं।

## मदद और सवाल

- कुछ काम नहीं कर रहा? Screen के ऊपर छोटे microphone पर click कीजिए और **Check Setup** चुनिए। वहाँ लिखा होगा कि क्या करना है। Sayso खुल ही नहीं रहा? [यहाँ देखिए](docs/install.md#4-open-anyway) (English में)।
- और जानना है? [Sayso कैसे चलाएँ](docs/guide.md) · [सफ़ाई और हिन्दी शब्द](docs/clean-up.md) · [Settings](docs/settings.md) (तीनों English में)
- कोई गलती मिली, या कोई idea है? [हमें यहाँ बताइए](https://github.com/syahi-labs/sayso/issues/new/choose), हिन्दी में भी चलेगा। इसके लिए GitHub का free account चाहिए। वहाँ लिखी बात सब पढ़ सकते हैं, इसलिए अपनी निजी बातें या recordings न डालें।

## Developers के लिए

[Source से चलाएँ](docs/developers.md) · [योगदान](CONTRIBUTING.md) · [क्या बदला](CHANGELOG.md) · [Security की समस्या बताएँ](SECURITY.md)

## Licence

Free और open source, [Apache License 2.0](LICENSE) के तहत। दूसरों के बनाए हिस्सों की list [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) में है।
