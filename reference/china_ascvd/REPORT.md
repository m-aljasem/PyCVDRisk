# China ASCVD risk flowchart (2023 Chinese lipid guideline): verification report

## 1. Sources

Li JJ et al. 2023 Chinese guideline for lipid management. Front Pharmacol 2023;14:1190934, https://doi.org/10.3389/fphar.2023.1190934 (PMC10498001; CC BY), Figure 1 and its caption, section 5 and the key points of section 5. The figure was read from the journal's image. Code: `src/cvd_risk/china_ascvd/china_ascvd.py`.

## 2. References sought

CRAN, PyPI, npm and GitHub were searched for implementations and the hits screened by hand. None was found on CRAN, PyPI or GitHub; the npm hits were unrelated. China-PAR, already in the package, is a different model and was not used as a reference.

## 3. Comparison with the developers' material

Fixed material (level C): `tests/china_ascvd/test_china_ascvd.py`, with the chart typed again from the figure as printed: all 21 cells of the 10-year chart, for both sexes, at both edges of each cholesterol column by TC and by LDL-C, and by each of them alone; HDL-C, the men's age limit and smoking at their edges; each of the three direct high-risk criteria, with the LDL-C limit and the diabetes age limit at their edges; the lifetime step at the edges of SBP, DBP, non-HDL-C and BMI and at its age limit; the secondary-prevention rule; invalid inputs. All agree with the figure.

## 4. Findings

1. The text says that those "over 55 years of age with a moderate 10-year risk" should be evaluated for lifetime risk; the figure and the key points say age <55 years. The figure is followed.
2. A cholesterol column is defined by TC or LDL-C ("3.1<=TC<4.1 or 1.8<=LDL-C<2.6"). When the two fall in different columns the figure does not say which governs; the higher column is used.
3. The chart has no column for TC below 3.1 and LDL-C below 1.8 mmol/L; such values use the first column.
4. The caption that defines the chart's risk factors is garbled in the published text ("smoking, love HDL-C, and age >45,155 years (male/female)") and gives no threshold for low HDL-C. It is read as smoking, HDL-C <1.0 mmol/L (the figure's threshold in the lifetime step) and age >=45 years for men or >=55 for women.
5. The first high-risk factor for secondary prevention is printed "LDL-C <= 1.8 mmol/L, recurrence of severe ASCVD events". The function takes the count of high-risk factors from the caller and quotes the list as printed.

## 5. Open items

- No executable reference: the evidence is level C only.
- Readings 2 to 5 to be checked against the Chinese-language original of the guideline by a reader of Chinese.
