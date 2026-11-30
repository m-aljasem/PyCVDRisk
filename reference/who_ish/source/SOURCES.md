# Source documents (not redistributed)

The publisher documents used to verify this score are not included in the repository. To rerun the checks
that read them, download each one from the link below and save it in this folder under the file name shown;
those checks are skipped when the file is absent. The SHA-256 is that of the copy used for the verification,
so you can confirm that you have the same file.

| File | Document | Where to get it | SHA-256 |
|---|---|---|---|
| `who2007_guideline.pdf` | WHO. Prevention of cardiovascular disease: guidelines for assessment and management of cardiovascular risk. Geneva, 2007 (ISBN 978 92 4 154717 8) | https://www.who.int/publications/i/item/9789241547178 | `7d212c3718d7e68669c14f5f3f3e56f1f1f7f55a444169519b0d883f1612f8f5` |
| `simplifiedtools-m2.pdf` | WHO/ISH risk prediction charts for 14 WHO epidemiological sub-regions (WHO 2012), the cell values of the package | https://www.ncbi.nlm.nih.gov/books/NBK148602/bin/simplifiedtools-m2.pdf (one of the simplified tools of WHO's *Prevention and Control of Noncommunicable Diseases: Guidelines for Primary Health Care in Low Resource Settings*, 2012, ISBN 978 92 4 154839 7: https://www.ncbi.nlm.nih.gov/books/NBK148602/) | `fab12e4dfd72bc7af18f1f1f8b52033bcf06e22bf05f99ead99ad9375b6533e3` |
| `9789241547253_eng.pdf` | WHO. Prevention of cardiovascular disease: pocket guidelines (WHO/ISH charts for the South-East Asia Region). Geneva, 2007 (ISBN 978 92 4 154725 3) | https://iris.who.int/handle/10665/43786 | `ab4beff8d7784bcad3f362fadf535d5f176f407ae8f24fff2dc2602446045de8` |
| `Pocket CVD manual English.pdf` | WHO. Prevention of cardiovascular disease: pocket guidelines (WHO/ISH charts for the African Region). Geneva, 2007 (ISBN 978 92 4 154726 0) | https://www.afro.who.int/sites/default/files/2017-06/Pocket%20CVD%20manual%20English.pdf (also https://iris.who.int/handle/10665/43787) | `6ad61e0b717077a63359551e616d0d337f0f87a7d319809d22e6c4cd7998b64c` |

The three chart documents are read only by `read_charts.py` and `charts.py`, which take their paths as arguments
and check the SHA-256; every cell read is stored in `../fixtures/`, so the tests need none of them.
