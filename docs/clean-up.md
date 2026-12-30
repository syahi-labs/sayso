# Clean-up and Hindi words

After speech becomes text, Sayso tidies it. You pick how much: Off, Light or Polished. All three are on the Styles page of the Sayso window, and the menu has Light and Polished under Clean-up.

- [Off, Light and Polished in short](#off-light-and-polished-in-short)
- [Light in detail](#light-in-detail)
- [Polished in detail](#polished-in-detail)
- [Clean-up on your own server](#clean-up-on-your-own-server)
- [Off](#off)
- [What every level does](#what-every-level-does)
- [Hindi words: Devanagari or Roman script](#hindi-words-devanagari-or-roman-script)

Settings named here, such as `refine.backend`, live in the [settings file](settings.md#the-settings-file). In that file `"basic"` is Light, `"smart"` is Polished, `"none"` is Off, and `"openai"` means [your own server](#clean-up-on-your-own-server).

<a name="basic-and-smart-in-short"></a>

## Off, Light and Polished in short

- **Off**. Your words as the speech model wrote them, with only [a few small fixes](#off).
- **Light** (the default). Built in, no download. It removes filler sounds like "um" and "uh", fixes spacing and punctuation, and capitalises the start of a sentence. It never adds, drops or reorders a word.
- **Polished** (optional). A small model, about 400 MB, that runs on your Mac: Qwen3-0.6B, which we trained further for this. The first time you choose Polished, Sayso downloads it once from `models.syahi.sh` and checks it against a pinned SHA256 before using it. The menu shows the progress and has a Cancel row. After that it works offline. It also removes fillers that Light cannot tell from real words, and can add a missing question mark. If it ever changes your words, Sayso pastes the Light clean-up of what you said instead.

If you run a language model server yourself, the settings file can send the text there instead: see [Clean-up on your own server](#clean-up-on-your-own-server).

<a name="basic-in-detail"></a>

## Light in detail

The default. `refine.backend = "basic"`. Built in, rules only, no model, no download. It does four things, in this order, and nothing else:

1. Removes standalone filler sounds: um, umm, uh, uhh, erm, hmm, ah, and the Hindi अं, अम्म, उम्म, हम्म. Whole tokens only, in lower case or Capitalised form, with any comma stuck to them. A sound that is also a word or abbreviation (mm, er, hm, हं) or sits next to a digit (`5 mm`) is kept; add such words yourself with `basic_fillers_extra`.
2. Tidies spacing and punctuation: no space before `, . ? ! ।`, one space after, doubled marks collapsed, and the English word "i" written as "I". A number such as `.5` or a name such as `.env` keeps the space before it, and so do a comma right before a digit (`5 ,600`) and `:30` after a word.
3. Capitalises the first letter of each sentence when it starts with a plain Latin word. Devanagari is never changed.
4. Adds a closing mark when there is none: `।` if the last word is Devanagari, otherwise `.` (the same rule the final tidy-up applies). An existing `?`, `!` or `...` is kept, and text that ends in a code call like `run(x)` is left alone.

Words that are only sometimes fillers (like, you know, matlab, toh, basically, so, na) are left alone, because telling the two uses apart needs a model.

Light cannot add, drop or reorder a word: it checks its own output against the input, and if the words differ in any way it pastes the input unchanged.

The settings for Light, in `~/.config/sayso/config.toml`:

    [refine]
    backend = "basic"                        # basic | smart | openai | none
    fallback = "basic"                       # basic | raw, used by smart and openai
    basic_fillers_extra = ["arre", "ehh"]    # more filler tokens to remove
    basic_keep = ["ah"]                      # tokens to never remove, built in or extra

Light treats every mode as `clean`. The `hindi`, `english` and `formal` modes need a model, so under Light they get the same four steps and no translation.

Known limits of Light: a brand typed in lower case (git, iphone) gets a capital at the start of a sentence, a lone "i" in code or a list is written "I", and a full stop after an abbreviation such as `a.m.`, `prof.` or `रु.` is read as part of it.

<a name="smart-in-detail"></a>

## Polished in detail

`refine.backend = "smart"`, or choose Polished in the menu or on the Styles page. A small model (Qwen3-0.6B by Alibaba's Qwen team, trained further by us, about 400 MB), run on this Mac with llama.cpp and the GPU, so it works offline.

Choosing Polished for the first time downloads the model once (the menu shows the progress and has a Cancel row); after that nothing is downloaded.

It removes filler words that Light cannot tell from real ones, fixes punctuation, can add a missing question mark, and goes through the same word checks as an answer from [your own server](#clean-up-on-your-own-server): if it drops, adds or reorders a word, changes a number, flips the script, or runs over `refine.timeout_s`, Sayso pastes the Light clean-up of your words instead.

It does `mode = clean` only. From source: `uv sync --extra whispercpp --extra smart`.

Known limits of Polished: the model decides which sentence is a question, and it can be wrong both ways.

- It can miss a question: one that the speech model ended with a full stop or a danda often keeps that mark, in Hindi most of all.
- It can also put a question mark on a statement, mostly on one with a question word in it ("क्या कमाल का मैच था।").
- A dictation of up to about 8 words with no filler word in it skips the model, so a missing question mark stays missing there.
- Sayso does not add question marks from a list of question words, because the same words begin and end plain statements ("When you reach home, call me.").

## Clean-up on your own server

Light and Polished need nothing set up. If you run a language model server yourself, or pay for one, Sayso can use it for the clean-up. Any server that answers `POST {base_url}/chat/completions`, the usual OpenAI-style address, works: [Ollama](https://ollama.com), [LM Studio](https://lmstudio.ai), a llama.cpp server, vLLM or a hosted API.

**This sends the text you dictate to that server.**

It is `refine.backend = "openai"`, in the settings file only (`~/.config/sayso/config.toml`). For Ollama on this Mac:

    [refine]
    backend = "openai"
    base_url = "http://localhost:11434/v1"   # LM Studio: http://localhost:1234/v1
    model = "your-model-id"                  # as listed by the server; for Ollama, by `ollama list`

Quit and reopen Sayso. The menu then says "Clean-up goes through your server" and ticks no level, and the Styles page shows Polished with the same words. Choosing Polished on the Styles page keeps your server, also after Off.

To stop using the server, choose Light or Polished on This Mac in the menu, or Light on the Styles page. That sets `backend`; your address and model stay in the file. If Polished on This Mac has to download its model first, your server goes on until the model is there. To go back to your server, set `backend = "openai"` again.

- **The address (`refine.base_url`).** There is no default. A server on this Mac may use `http://`. Any other host must use `https://`, and Sayso refuses to start with `http://` to a host that is not on this Mac. The server's certificate has to come from a public authority. One you made yourself is refused. Proxy settings are ignored, and redirects are not followed.
- **The key.** If the server needs one, put it in the `SAYSO_REFINE_API_KEY` environment variable (or name another variable in `refine.api_key_env`; set it to `""` to never use a key). The key is never read from the config file, never printed, and never written to history. A local server needs no key.
- **When it does not answer.** A request that has not finished within `refine.timeout_s` is dropped. Then, or after an error, Sayso pastes the Light clean-up of your words. Set `refine.fallback = "raw"` to paste the bare text instead. `sayso doctor` lists the server's models to check it is up, without sending any dictation text.
- **A model that thinks first.** Some models think before they answer, and Sayso cannot turn that off yet. Such an answer may come too late or be cut off, and you then get the Light clean-up. A model that answers at once suits better.
- **The checks.** An answer goes through the same word checks as one from the Polished clean-up model, and an answer that fails is replaced by the Light clean-up. In `clean` and `formal`, a number, such as a dose, a price or a one-time code, and a name such as `.env` must come back as heard. The check misses a changed mark between two separate numbers (`5 ,600` to `5 600`), a letter said twice beside a single number (`A A 4` to `A 4`), and a number word it does not know, said twice (`dozen dozen` to `dozen`). In `formal`, which may change words, it also misses a number with only one or two number words (`two` to `three`) and a word next to a number (`5 pm` to `5 am`). In `hindi` and `english`, where a model may write a number another way, it does not look at numbers.

Up to now Sayso also had `refine.backend = "ollama"`. It was removed, and Sayso reads it as `basic`, so Light runs on your Mac. To keep using Ollama, set it up as above.

An Ollama on another computer needs an address that starts with `https://`. Ollama itself answers `http://` only, so put a web server such as nginx in front of it.

The settings that only Ollama read (`refine.host`, `keep_alive`, `num_ctx`, `ollama_num_parallel`, `refiner_vram_gb_default`, `yield_min_free_margin_gb`, `yield_to_gpu_work`) do nothing any more and can be deleted.

## Off

`refine.backend = "none"` pastes what the speech model wrote, with only the small fixes every level makes: names are corrected, spacing and end marks are tidied, a repetition is trimmed, a long dash becomes a comma, or a hyphen or minus sign beside a number (5-6, -5), quotes around the whole text are removed, and a hello said on its own is written in English (हलो becomes hello, see [below](#english-words-the-speech-model-wrote-in-devanagari)).

`refine.strength` (`off`, `light` or `polished`, default `light`) is how the Sayso window turns clean-up off and on.

`off` runs no clean-up, whatever `refine.backend` says (a speech server that also cleans up is told not to). Check Setup and `sayso doctor` then check and contact no clean-up server, and the `sayso run` ready line says `refine=off`.

`light` and `polished` both run the level `refine.backend` names. So to choose Polished in the file, set `backend = "smart"`: `strength = "polished"` alone still runs Light. The file downloads nothing, so choose Polished in the menu once to get the model. Until then Light runs.

Choosing Light or Polished in the menu while `strength` is `off` sets it back to `light` or `polished`.

<a name="what-every-tier-does"></a>

## What every level does

At every level, a full stop after a sentence that ends in Devanagari becomes a danda, unless a closing quote or bracket follows it. The full stop of a common abbreviation (`डॉ.`, `रु.`, `कि.मी.`) stays, but not that of initials (`बी.ए.`). The one after each number of a list that counts up from 1 stays too (`1. दूध 2. ब्रेड`). So a sentence that ends in `रु.` gets no danda, and two sentences that end in 1 and in 2 are taken for a list.

## Hindi words: Devanagari or Roman script

`refine.hindi_script` says how the Hindi words of a dictation are written. English words usually come out in English letters either way.

    [refine]
    hindi_script = "roman"    # devanagari (the default) | roman

- `devanagari`: Hindi words in Devanagari, as the speech model writes them: "कल की मीटिंग कैंसिल हो गई".
- `roman`: Hindi words the way people type Hinglish in chat, with no accents and without the vowels people skip ("milte", not "milate"): "kal ki meeting cancel ho gayi". An English word the speech model wrote in Devanagari (मीटिंग, कैंसिल) comes back in its English spelling (meeting, cancel).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/guide-dark.png">
  <img alt="The setup guide at its step Language display: Hindi words in Devanagari, or in Roman script, like you text." src="images/guide-light.png" width="560">
</picture>

The setup guide asks for this, and the Styles page of the Sayso window changes it (Language display: Roman script, like you text, or Devanagari). It applies from the next dictation, at every level of clean-up, Off included, and to the text a speech server sends back.

Sayso writes the words on this Mac after the clean-up, from spelling rules and two word lists in `src/sayso/roman/`: no model, no download, no network.

### Capitals and full stops

A sentence that starts with a Hindi word gets a capital after a clean-up, as Light gives an English word one, and also when Polished or your own server is not asked about a short line because it is already clean.

With clean-up Off, or when a failed clean-up pastes the text as it came, no word gets a capital.

A danda after a word now in Roman letters becomes a full stop, and so does one after a number that is a sentence of its own next to such a word (Theek hai. 500.).

From a speech server, the Roman words get capitals after the server's clean-up or its short-line skip, and none after a server fallback or when the server gave way to other work: its reply does not say whether its Light clean-up ran then.

### What is never changed

Only the script of a Hindi word changes. Latin words, numbers, punctuation, line breaks, web and email addresses and @handles (a Devanagari part included), everything between a pair of backticks on one line, a word holding a lone backtick, and a fenced code block are copied as they are, and the number of words never changes.

Three Devanagari signs take their Roman form: the digits ० to ९ become 0 to 9, the abbreviation sign (डॉ॰) a full stop, and the double danda ॥ a danda, which then becomes a full stop after a Roman word. A colon typed for the sign in दुःख (दु:ख) and a zero typed for the one in डॉ॰ (डॉ०) are read as those signs.

A name your [vocabulary](settings.md#your-dictionary-file) writes in Latin letters stays exactly as written there, and so does a Devanagari word or phrase in your Dictionary with no "heard as" spelling, a hyphen or a dot in it included (the Dictionary page lists it as "kept in Devanagari").

If Sayso cannot write a word cleanly, such as a rare letter it does not know, it pastes the whole dictation in Devanagari rather than guess, and `sayso run` tags the line `devanagari:unknown_letter`.

The history keeps how many words were written in Roman script, that reason code, and `original_same` when the words before clean-up, written in Roman script too, are the paste's words but for capitals, punctuation other than a question mark, and extra spaces (see below, and [The recording bar](guide.md#the-recording-bar) for the marks that do count), never a word.

### English words the speech model wrote in Devanagari

An English word comes back only when its Devanagari spelling is on the step's own list: about 1,360 everyday words, months, places, acronyms such as OTP and UPI, and some widely known app names people dictate, which come back spelled the usual way.

A name that is also an everyday word comes back by the sense people dictate: as the everyday word, in lower case, when that sense is often dictated too, since Sayso cannot tell which one is meant, and otherwise spelled as the name.

Nouns come back in their plurals too (meetings, files, OTPs), and common spelling variants are known. Any other word is spelled by rule, as it sounds.

A few words are Hindi and English at once, such as बस (bas, or bus), लेट (let, or late) and सर (sar, or sir): they always come out as the Hindi word.

All of this is for Roman script. With Hindi words in Devanagari, an English word that the speech model wrote in Devanagari stays as it is, except for many of the words in your [Dictionary](settings.md#your-dictionary-file). One word comes back without that: a hello. When हलो, हेलो, हैलो, हालो or अलो is the only Devanagari word in a dictation, said once or more often, it is pasted in English (हलो becomes Hello, or hello with clean-up Off), at every level of clean-up and in the text a speech server sends back. When your Dictionary writes one of these spellings, alone or inside a phrase, every hello stays in Devanagari. Use Original brings back the words as heard.

### With styles and Use Original

An app whose [style](settings.md#a-different-style-for-each-app) is `hindi` keeps Devanagari: that style asks for every word in Devanagari, and it wins.

Show Original on the History page shows the words as the speech model wrote them. [Use Original](guide.md#use-original) puts them back the way that dictation wrote its Hindi words, whatever the setting is now: when it wrote them in Roman script, by the same rules, with no capital added, and a danda after a word in Roman letters becomes a full stop, as in the paste. The recording bar compares their words with the paste's in that script, so a capital at the start of a sentence is no reason for it to offer Use Original.

When the original is the pasted text itself, there is nothing to put back: Use Original says the original is already in place. That is how it is with clean-up Off, unless a name was corrected, spacing or an end mark was tidied, a repetition was trimmed, a long dash became a comma or a hyphen, quotes around the whole text were removed, or a hello said on its own was written in English.

`uv run python scripts/eval_hindi_script.py` measures it on the made-up lines in `tests/fixtures/hindi_script/`.
