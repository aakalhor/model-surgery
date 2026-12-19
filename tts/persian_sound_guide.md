# Persian sound and grammar guide (for the editor model)

Draft v0 by Claude, Dec 18, 2026. **To be corrected by Amirali (native speaker) before any run.**
Target register: formal reading Persian (as in audiobooks and news), Tehran pronunciation.
Transcription: IPA.

## 1. Consonants (23)

| Letter(s) | IPA | How it is made | Closest English sound | Status |
|---|---|---|---|---|
| پ | p | lips, voiceless stop, aspirated | p in "pin" | shared |
| ب | b | lips, voiced stop | b | shared |
| ت ط | t | tongue tip on teeth/ridge, voiceless, aspirated | t in "tin" (never flapped) | shared |
| د | d | tongue tip, voiced stop | d (never flapped) | shared |
| ک | k (before i, e: [c]) | back of tongue, voiceless, aspirated | k in "kit" | shared |
| گ | g (before i, e: [ɟ]) | back of tongue, voiced | g | shared |
| ع ء | ʔ | glottal stop: a brief full closure in the throat | the catch in "uh-oh" | **missing as a phoneme** |
| ق غ | ɢ ~ ʁ | uvular: back of tongue against the uvula, voiced; a stop at word start, often a fricative between vowels | none (like a voiced, deeper g; French "r" when fricative) | **missing** |
| ف | f | lip-teeth fricative | f | shared |
| و | v | lip-teeth, voiced | v | shared |
| س ص ث | s | | s | shared |
| ز ذ ض ظ | z | | z | shared |
| ش | ʃ | | sh | shared |
| ژ | ʒ | | s in "measure" | shared (rare in English) |
| خ | x | back of tongue near the soft palate, **voiceless fricative**: the k position, but with air hissing through | none (Scottish "loch", German "Bach") | **missing** |
| ه ح | h | | h, but also pronounced between and after vowels (e.g. word-final in ده /dæh/) | shared (new positions) |
| چ | tʃ | | ch | shared |
| ج | dʒ | | j | shared |
| م | m | | m | shared |
| ن | n | | n | shared |
| ل | l | always "light" l, even at word end | l in "leaf" (never the dark l of "full") | shared |
| ر | ɾ, trilled r when doubled | tongue tip taps the ridge once; **doubled ر (ـرّ) is a trill** (several taps) | the American flap in "butter"/"water" (not the English r of "red") | tap: shared with the flap; **trill: missing** |
| ی | j | | y in "yes" | shared |

Notes for building the missing sounds:
- **x** = place of **k** + manner of **f/s/h** (voiceless fricative). Think "k, but don't close: keep the air hissing".
- **ɢ/ʁ** = voiced, further back than **g**. Between vowels it softens to a voiced fricative: "the voiced partner of x, made a little further back".
- **ʔ** = a short silence with a sharp onset, like the gap in "uh-oh". It appears between vowels (سعید sæʔid), before consonants (بعد bæʔd), and at the start of every vowel-initial word (آب [ʔɒb]).
- **Trilled r** = 2–4 quick taps, a fast periodic interruption, voiced.

## 2. Vowels (6) and diphthongs

| Letter | IPA | Description | Closest English | Note |
|---|---|---|---|---|
| ـَ (zebar; usually unwritten) | æ | front, open, short | a in "cat", a bit more open | shared |
| ـِ (zir; usually unwritten) | e | front, mid, **pure (no glide)** | e in "bed" | English "ay" glides; Persian does not |
| ـُ (pish; usually unwritten) | o | back, mid, rounded, **pure** | o in British "pot" raised; not the "oh" glide [oʊ] | partly shared |
| آ ا | ɒ | back, open, **rounded** | o in British "lot"; a in American "father" with rounded lips | partly shared |
| ای ی | i | front, close | ee in "see", no glide | shared |
| او و | u | back, close, rounded | oo in "food", no glide | shared |
| | ej | | ay in "day" | shared |
| | ow | | o in "go" (formal: ow) | shared |

Short vowels (æ, e, o) are **not written** in normal text, so the text-to-phoneme step must supply them.

## 3. Syllables and rhythm

- Syllables are CV, CVC or CVCC. **No word starts with two consonants.** Loanwords get an added vowel: استکان estekɒn, اسکی eski.
- Every syllable starts with a consonant. A word that looks vowel-initial starts with a glottal stop: اسب [ʔæsb].
- **Gemination:** a doubled consonant (tashdid ّ, often unwritten) is held about twice as long: اما æmmɒ, بنّا bænnɒ.
- Vowel length is not phonemic, but æ, e, o are shorter than ɒ, i, u.
- Rhythm is more syllable-timed than English. **Unstressed vowels keep their full quality and are not reduced to schwa.** That is a key difference from English.

## 4. Stress

- **Nouns and adjectives: last syllable.** کتاب keˈtɒb, کتاب‌ها ketɒbˈhɒ, بزرگ boˈzorg.
- **Clitics and endings are unstressed** and leave stress where it was:
  - Ezafe -e: keˈtɒb-e man;
  - indefinite -i: keˈtɒb-i;
  - possessives -æm, -æt, -æʃ;
  - the object marker rɒ;
  - personal verb endings.
- **Verbs:**
  - the prefix mi- takes the stress: ˈmi-rævæm;
  - negative næ-/ne- takes the stress: ˈnæ-ræftæm;
  - the simple past stresses the last syllable of the past stem, not the ending: ˈræft-æm, xoˈrd-æm — **[Amirali: please check]**;
  - imperatives with be-/bo-: ˈbo-ro.
- **Vocatives** are stressed on the first syllable: ˈmaryam!

## 5. Ezafe

The linking vowel between a noun and what modifies it, almost never written:
- after a consonant: **-e**, as in کتاب خوب ketɒb-e xub "good book";
- after ɒ, u: **-je**, as in دانای بزرگ dɒnɒ-je bozorg, روی میز ru-je miz;
- after silent ه (final -e): **-je**, as in خانهٔ ما xɒne-je mɒ;
- after i: often just **-je** or a lengthened i.

It is unstressed and short, and it binds the phrase together rhythmically: no pause before it.

## 6. Sentence melody

- Word order is SOV: the verb comes last. Statements end in a **fall** on the verb.
- **Yes/no questions** keep the statement's word order and end in a **rise**. The optional آیا ɒjɒ goes at the start.
- **Wh-questions** (چه، کی، کجا، چرا) put the main pitch peak on the question word, then fall.
- The pitch accent sits on the stressed syllable of the focused word. Older information after the focus is spoken flat and low.
- Commas and clause boundaries end in a slight rise ("more is coming").

## 7. Things English speakers (and an English TTS) typically get wrong

1. Making e and o into glides ("ay", "oh"). Persian e and o are pure.
2. Reducing unstressed vowels to schwa. Persian keeps every vowel full.
3. The English r of "red". Persian ر is a tap, or a trill when doubled.
4. The dark l of "full". Persian l is always light.
5. Flapping t/d between vowels, as in American "water". Persian t and d are never flapped.
6. Initial stress on nouns. Persian nouns are stressed at the end.
7. Dropping h after vowels (ده dæh, صبح sobh). Persian pronounces it.
8. No glottal stop in بعد, سعید. It must be there.
