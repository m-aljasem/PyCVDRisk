// Run one third-party JavaScript or TypeScript implementation, unmodified, on a population.
// usage: node reference/third_party/run_js.mjs <id> <fetch dir> <in.jsonl> <out.jsonl>
// Input rows use this package's argument names; each adapter below only renames them into the implementation's
// own input object and reads its output. The implementation's files are loaded as published: CommonJS through
// require, TypeScript by Node's type stripping (node >= 22.18). Module hooks supply only what a page would: the
// `zod` dependency (medikquantis) and, for the Cerner app, stand-ins for the browser globals and the two libraries
// it imports for its user interface (jQuery's Deferred, the Canadarm logger), which the risk function never calls.
import fs from "node:fs";
import path from "node:path";
import { createRequire, registerHooks } from "node:module";
import { pathToFileURL } from "node:url";

const [id, dir, inFile, outFile] = process.argv.slice(2);
const require = createRequire(import.meta.url);
const pkg = (p) => path.join(dir, id, p);
const one = (p) => { const d = path.join(dir, id); const top = fs.readdirSync(d)[0]; return path.join(d, top, p); };

const STUBS = {
  canadarm: "export default {};",
  jquery: "export default { Deferred: () => ({ resolve() {}, reject() {}, promise() { return {}; } }) };",
};
registerHooks({
  resolve(spec, ctx, next) {
    if (spec === "zod") return { url: pathToFileURL(path.join(dir, "zod/package/lib/index.mjs")).href, shortCircuit: true };
    if (spec === "canadarm") return { url: "data:text/javascript," + encodeURIComponent(STUBS.canadarm), shortCircuit: true };
    if (spec.endsWith("/lib/jquery.min")) return { url: "data:text/javascript," + encodeURIComponent(STUBS.jquery), shortCircuit: true };
    return next(spec, ctx);
  },
});

const b = (v) => v === 1 || v === "1" || v === true;
const rows = fs.readFileSync(inFile, "utf8").trim().split("\n").map((l) => JSON.parse(l));
const ETH = ["white_or_not_stated", "indian", "pakistani", "bangladeshi", "other_asian", "black_caribbean",
             "black_african", "chinese", "other"];
const SMK = ["non", "ex", "light", "moderate", "heavy"];

async function adapter() {
  switch (id) {
    case "ascvdcalc": {  // returns a string such as "4.2%" (two significant digits)
      const m = require(pkg("package/dist/ascvdcalc.min.js"));
      return (r) => parseFloat(m.calculateASCVDEstimate({
        age: r.age, sex: r.sex, race: r.race === "african_american" ? "africanAmerican" : "white",
        totalChol: r.total_chol, hdl: r.hdl_chol, systolicBp: r.sbp, isSmoker: b(r.smoker),
        isDiabetic: b(r.diabetes), treatedHTN: b(r.bp_treated) })) / 100;
    }
    case "precisa": {  // percent, no rounding; white equations for everyone
      const m = require(pkg("package/dist/index.cjs")).indices;
      return (r) => { const v = m.calculateASCVD({ age: r.age, sex: r.sex === "female" ? "F" : "M",
        biomarkers: { Cholesterol: r.total_chol, HDL: r.hdl_chol },
        userInputs: { systolicBP: r.sbp, bpTreatment: b(r.bp_treated), smoking: b(r.smoker), diabetes: b(r.diabetes) } });
        return v == null ? null : v / 100; };
    }
    case "cerner": {  // percent rounded to 0.1
      globalThis.window = globalThis;
      const m = (await import(pathToFileURL(one("app/load_fhir_data.js")).href)).default;
      return (r) => { const v = m.computeTenYearScore({ age: r.age, gender: r.sex, totalCholesterol: r.total_chol,
        hdl: r.hdl_chol, systolicBloodPressure: r.sbp, relatedFactors: { hypertensive: b(r.bp_treated),
        smoker: b(r.smoker), diabetic: b(r.diabetes), race: r.race === "african_american" ? "aa" : "white" } });
        return v == null ? null : v / 100; };
    }
    case "medikquantis": {  // formula() without the zod input check; percent rounded to 0.1 (scores: points)
      const src = (f) => pathToFileURL(one(`packages/calculators/src/${f}.ts`)).href;
      const score = process.env.SCORE;
      if (score === "pce") {
        const m = await import(src("ascvd"));
        return (r) => m.formula({ sex: r.sex, race: r.race === "african_american" ? "african_american" : "white_or_other",
          age: r.age, totalCholesterolMgDl: r.total_chol, hdlMgDl: r.hdl_chol, systolicBpMmHg: r.sbp,
          treatedForHypertension: b(r.bp_treated), diabetes: b(r.diabetes), smoker: b(r.smoker) }) / 100;
      }
      if (score === "score2" || score === "score2_op") {
        const m = await import(src("score2"));
        return (r) => m.formula({ sex: r.sex, age: r.age, smoker: b(r.smoker), systolicBpMmHg: r.sbp,
          totalCholesterolMmolL: r.total_chol, hdlMmolL: r.hdl_chol }) / 100;
      }
      if (score === "cha2ds2_vasc") {
        const m = await import(src("cha2ds2vasc"));
        return (r) => m.formula({ age: r.age, sex: r.sex, chf: b(r.heart_failure), hypertension: b(r.hypertension),
          diabetes: b(r.diabetes), strokeOrTia: b(r.stroke_tia_te), vascularDisease: b(r.vascular_disease) });
      }
      if (score === "has_bled") {
        const m = await import(src("hasbled"));
        return (r) => m.formula({ age: r.age, uncontrolledHypertension: b(r.hypertension),
          abnormalRenalFunction: b(r.abnormal_renal), abnormalLiverFunction: b(r.abnormal_liver),
          strokeHistory: b(r.stroke), bleedingHistoryOrPredisposition: b(r.bleeding), labileInr: b(r.labile_inr),
          drugsPredisposingToBleeding: b(r.drugs), alcoholExcess: b(r.alcohol) });
      }
      throw new Error(`medikquantis: no adapter for ${score}`);
    }
    case "qrisk3_2017_js": {  // percent
      const m = require(pkg("package/index.js")).default;
      return (r) => m({ sex: r.sex === "male" ? "m" : "f", age: r.age, atrialFibrillation: b(r.af),
        atypicalAntipsychotics: b(r.atypical_antipsychotics), corticosteroids: b(r.corticosteroids),
        diagnosisOrTreatmentErectileDysfunction: b(r.erectile_dysfunction), migraine: b(r.migraine),
        rheumatoidArthritis: b(r.rheumatoid_arthritis), chronicKidneyDisease345: b(r.ckd),
        severeMentalIllness: b(r.severe_mental_illness), systemicLupusErythematosis: b(r.sle),
        treatedForHypertension: b(r.bp_treated), diabetesType1: r.diabetes === "type1",
        diabetesType2: r.diabetes === "type2", bmi: r.bmi, ethnicity: ETH.indexOf(r.ethnicity) + 1,
        familyCardioVascularDisease: b(r.family_history), cholesterolHdlRatio: r.chol_hdl_ratio,
        systolicBloodPressure: r.sbp, systolicBloodPressureStandardDeviation: r.sbp_sd,
        smokerCategory: SMK.indexOf(r.smoking), townsendDeprivation: r.townsend }) / 100;
    }
    case "sisuwellness": {  // percent
      const m = require(pkg("package/build/qrisk3.js"));
      const i = (v) => (b(v) ? 1 : 0);
      return (r) => m.calculateScore({ sex: r.sex, age: r.age, atrialFibrillation: i(r.af),
        onAtypicalAntipsychoticsMedication: i(r.atypical_antipsychotics), onRegularSteroidTablets: i(r.corticosteroids),
        diagnosisOrTreatmentOfErectileDisfunction: i(r.erectile_dysfunction), migraine: i(r.migraine),
        rheumatoidArthritis: i(r.rheumatoid_arthritis), chronicKidneyDiseaseStage345: i(r.ckd),
        severeMentalIllness: i(r.severe_mental_illness), systemicLupusErythematosus: i(r.sle),
        bloodPressureTreatment: i(r.bp_treated), diabetesType1: r.diabetes === "type1" ? 1 : 0,
        diabetesType2: r.diabetes === "type2" ? 1 : 0, bmi: r.bmi, ethnicity: ETH.indexOf(r.ethnicity) + 1,
        familyAnginaOrHeartAttack: i(r.family_history), cholesterolHdlRatio: r.chol_hdl_ratio,
        systolicBloodPressure: r.sbp, systolicStandardDeviation: r.sbp_sd, smokerStatus: SMK.indexOf(r.smoking),
        survivorSpan: 10, townsendScore: r.townsend }) / 100;
    }
    case "qrisk2_2014_js": {  // returns {score: percent, ...}
      const m = require(pkg("package/lib/index.js"));
      const i = (v) => (b(v) ? 1 : 0);
      return (r) => m[r.sex]({ age: r.age, b_AF: i(r.af), b_ra: i(r.rheumatoid_arthritis), b_renal: i(r.ckd),
        b_treatedhyp: i(r.bp_treated), b_type1: r.diabetes === "type1" ? 1 : 0, b_type2: r.diabetes === "type2" ? 1 : 0,
        bmi: r.bmi, ethrisk: ETH.indexOf(r.ethnicity) + 1, fh_cvd: i(r.family_history), rati: r.chol_hdl_ratio,
        sbp: r.sbp, smoke_cat: SMK.indexOf(r.smoking), surv: 10, town: r.townsend }).score / 100;
    }
    default:
      throw new Error(`no adapter for ${id}`);
  }
}

const f = await adapter();
const out = rows.map((r) => {
  try {
    const v = f(r);
    return JSON.stringify({ id: r.id, value: typeof v === "number" && Number.isFinite(v) ? v : null });
  } catch (e) {
    return JSON.stringify({ id: r.id, value: null, error: String(e.message || e).slice(0, 120) });
  }
});
fs.writeFileSync(outFile, out.join("\n") + "\n");
