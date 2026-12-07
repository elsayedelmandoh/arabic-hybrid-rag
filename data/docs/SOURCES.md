# Corpus sources

All 32 documents are plain-text extracts of Arabic Wikipedia articles on one subject area: artificial
intelligence, machine learning and the computing topics around them.

Text is from Wikipedia, licensed CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/).
Each article was truncated to its first 8000 characters so the corpus stays small enough to commit.
Fetched 2026-12-07 with `tools/fetch_corpus.py` (MediaWiki `action=query&prop=extracts&explaintext`).

| File | Article |
|---|---|
| `01_ذكاء_اصطناعي.txt` | [ذكاء اصطناعي](https://ar.wikipedia.org/wiki/%D8%B0%D9%83%D8%A7%D8%A1_%D8%A7%D8%B5%D8%B7%D9%86%D8%A7%D8%B9%D9%8A) |
| `02_تعلم_الآلة.txt` | [تعلم الآلة](https://ar.wikipedia.org/wiki/%D8%AA%D8%B9%D9%84%D9%85_%D8%A7%D9%84%D8%A2%D9%84%D8%A9) |
| `03_تعلم_عميق.txt` | [تعلم عميق](https://ar.wikipedia.org/wiki/%D8%AA%D8%B9%D9%84%D9%85_%D8%B9%D9%85%D9%8A%D9%82) |
| `04_شبكة_عصبونية_اصطناعية.txt` | [شبكة عصبونية اصطناعية](https://ar.wikipedia.org/wiki/%D8%B4%D8%A8%D9%83%D8%A9_%D8%B9%D8%B5%D8%A8%D9%88%D9%86%D9%8A%D8%A9_%D8%A7%D8%B5%D8%B7%D9%86%D8%A7%D8%B9%D9%8A%D8%A9) |
| `05_معالجة_اللغات_الطبيعية.txt` | [معالجة اللغات الطبيعية](https://ar.wikipedia.org/wiki/%D9%85%D8%B9%D8%A7%D9%84%D8%AC%D8%A9_%D8%A7%D9%84%D9%84%D8%BA%D8%A7%D8%AA_%D8%A7%D9%84%D8%B7%D8%A8%D9%8A%D8%B9%D9%8A%D8%A9) |
| `06_رؤية_حاسوبية.txt` | [رؤية حاسوبية](https://ar.wikipedia.org/wiki/%D8%B1%D8%A4%D9%8A%D8%A9_%D8%AD%D8%A7%D8%B3%D9%88%D8%A8%D9%8A%D8%A9) |
| `07_تعرف_الكلام.txt` | [تعرف الكلام](https://ar.wikipedia.org/wiki/%D8%AA%D8%B9%D8%B1%D9%81_%D8%A7%D9%84%D9%83%D9%84%D8%A7%D9%85) |
| `09_تعلم_مراقب.txt` | [تعلم مراقب](https://ar.wikipedia.org/wiki/%D8%AA%D8%B9%D9%84%D9%85_%D9%85%D8%B1%D8%A7%D9%82%D8%A8) |
| `10_انحدار_لوجستي.txt` | [انحدار لوجستي](https://ar.wikipedia.org/wiki/%D8%A7%D9%86%D8%AD%D8%AF%D8%A7%D8%B1_%D9%84%D9%88%D8%AC%D8%B3%D8%AA%D9%8A) |
| `11_انحدار_خطي.txt` | [انحدار خطي](https://ar.wikipedia.org/wiki/%D8%A7%D9%86%D8%AD%D8%AF%D8%A7%D8%B1_%D8%AE%D8%B7%D9%8A) |
| `12_شجرة_القرار.txt` | [شجرة القرار](https://ar.wikipedia.org/wiki/%D8%B4%D8%AC%D8%B1%D8%A9_%D8%A7%D9%84%D9%82%D8%B1%D8%A7%D8%B1) |
| `13_شعاع_الدعم_الآلي.txt` | [شعاع الدعم الآلي](https://ar.wikipedia.org/wiki/%D8%B4%D8%B9%D8%A7%D8%B9_%D8%A7%D9%84%D8%AF%D8%B9%D9%85_%D8%A7%D9%84%D8%A2%D9%84%D9%8A) |
| `14_تشات_جي_بي_تي.txt` | [تشات جي بي تي](https://ar.wikipedia.org/wiki/%D8%AA%D8%B4%D8%A7%D8%AA_%D8%AC%D9%8A_%D8%A8%D9%8A_%D8%AA%D9%8A) |
| `15_محول_تعلم_الآلة_.txt` | [محول (تعلم الآلة)](https://ar.wikipedia.org/wiki/%D9%85%D8%AD%D9%88%D9%84_%28%D8%AA%D8%B9%D9%84%D9%85_%D8%A7%D9%84%D8%A2%D9%84%D8%A9%29) |
| `16_نموذج_لغوي_كبير.txt` | [نموذج لغوي كبير](https://ar.wikipedia.org/wiki/%D9%86%D9%85%D9%88%D8%B0%D8%AC_%D9%84%D8%BA%D9%88%D9%8A_%D9%83%D8%A8%D9%8A%D8%B1) |
| `17_شبكة_عصبونية_التفافية.txt` | [شبكة عصبونية التفافية](https://ar.wikipedia.org/wiki/%D8%B4%D8%A8%D9%83%D8%A9_%D8%B9%D8%B5%D8%A8%D9%88%D9%86%D9%8A%D8%A9_%D8%A7%D9%84%D8%AA%D9%81%D8%A7%D9%81%D9%8A%D8%A9) |
| `20_ترجمة_آلية.txt` | [ترجمة آلية](https://ar.wikipedia.org/wiki/%D8%AA%D8%B1%D8%AC%D9%85%D8%A9_%D8%A2%D9%84%D9%8A%D8%A9) |
| `21_تعرف_المحارف_البصري.txt` | [تعرف المحارف البصري](https://ar.wikipedia.org/wiki/%D8%AA%D8%B9%D8%B1%D9%81_%D8%A7%D9%84%D9%85%D8%AD%D8%A7%D8%B1%D9%81_%D8%A7%D9%84%D8%A8%D8%B5%D8%B1%D9%8A) |
| `22_نموذج_حقيبة_الكلمات.txt` | [نموذج حقيبة الكلمات](https://ar.wikipedia.org/wiki/%D9%86%D9%85%D9%88%D8%B0%D8%AC_%D8%AD%D9%82%D9%8A%D8%A8%D8%A9_%D8%A7%D9%84%D9%83%D9%84%D9%85%D8%A7%D8%AA) |
| `23_خوارزميات_وراثية.txt` | [خوارزميات وراثية](https://ar.wikipedia.org/wiki/%D8%AE%D9%88%D8%A7%D8%B1%D8%B2%D9%85%D9%8A%D8%A7%D8%AA_%D9%88%D8%B1%D8%A7%D8%AB%D9%8A%D8%A9) |
| `24_منطق_ضبابي.txt` | [منطق ضبابي](https://ar.wikipedia.org/wiki/%D9%85%D9%86%D8%B7%D9%82_%D8%B6%D8%A8%D8%A7%D8%A8%D9%8A) |
| `25_نظام_خبير.txt` | [نظام خبير](https://ar.wikipedia.org/wiki/%D9%86%D8%B8%D8%A7%D9%85_%D8%AE%D8%A8%D9%8A%D8%B1) |
| `26_بيانات_ضخمة.txt` | [بيانات ضخمة](https://ar.wikipedia.org/wiki/%D8%A8%D9%8A%D8%A7%D9%86%D8%A7%D8%AA_%D8%B6%D8%AE%D9%85%D8%A9) |
| `27_حوسبة_سحابية.txt` | [حوسبة سحابية](https://ar.wikipedia.org/wiki/%D8%AD%D9%88%D8%B3%D8%A8%D8%A9_%D8%B3%D8%AD%D8%A7%D8%A8%D9%8A%D8%A9) |
| `28_علم_البيانات.txt` | [علم البيانات](https://ar.wikipedia.org/wiki/%D8%B9%D9%84%D9%85_%D8%A7%D9%84%D8%A8%D9%8A%D8%A7%D9%86%D8%A7%D8%AA) |
| `29_إنترنت_الأشياء.txt` | [إنترنت الأشياء](https://ar.wikipedia.org/wiki/%D8%A5%D9%86%D8%AA%D8%B1%D9%86%D8%AA_%D8%A7%D9%84%D8%A3%D8%B4%D9%8A%D8%A7%D8%A1) |
| `30_واقع_افتراضي.txt` | [واقع افتراضي](https://ar.wikipedia.org/wiki/%D9%88%D8%A7%D9%82%D8%B9_%D8%A7%D9%81%D8%AA%D8%B1%D8%A7%D8%B6%D9%8A) |
| `31_حوسبة_كمومية.txt` | [حوسبة كمومية](https://ar.wikipedia.org/wiki/%D8%AD%D9%88%D8%B3%D8%A8%D8%A9_%D9%83%D9%85%D9%88%D9%85%D9%8A%D8%A9) |
| `32_أمن_الحاسوب.txt` | [أمن الحاسوب](https://ar.wikipedia.org/wiki/%D8%A3%D9%85%D9%86_%D8%A7%D9%84%D8%AD%D8%A7%D8%B3%D9%88%D8%A8) |
| `33_جبر_خطي.txt` | [جبر خطي](https://ar.wikipedia.org/wiki/%D8%AC%D8%A8%D8%B1_%D8%AE%D8%B7%D9%8A) |
| `34_نظرية_الاحتمال.txt` | [نظرية الاحتمال](https://ar.wikipedia.org/wiki/%D9%86%D8%B8%D8%B1%D9%8A%D8%A9_%D8%A7%D9%84%D8%A7%D8%AD%D8%AA%D9%85%D8%A7%D9%84) |
| `35_إحصاء.txt` | [إحصاء](https://ar.wikipedia.org/wiki/%D8%A5%D8%AD%D8%B5%D8%A7%D8%A1) |

Chunk ids are `<file>#<chunk index>`; the index is rebuilt from these files, so the corpus is reproducible from this list.
