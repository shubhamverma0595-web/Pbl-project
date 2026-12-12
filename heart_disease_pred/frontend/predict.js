// ===== Predict page =====
var FIELDS = ["age", "sex", "cp", "trestbps", "chol", "fbs",
              "restecg", "thalach", "exang", "oldpeak", "slope"];

var LABELS = {
  age: "Age", sex: "Sex", cp: "Chest pain type", trestbps: "Blood pressure",
  chol: "Cholesterol", fbs: "Blood sugar", restecg: "Resting ECG",
  thalach: "Max heart rate", exang: "Exercise angina", oldpeak: "ST depression",
  slope: "ST slope"
};

var SAMPLES = {
  positive: {
    label: "Positive sample loaded (patient with heart disease)",
    data: { age: 58, sex: 1, cp: 4, trestbps: 140, chol: 289, fbs: 0,
            restecg: 0, thalach: 120, exang: 1, oldpeak: 2.0, slope: 2 }
  },
  negative: {
    label: "Negative sample loaded (healthy patient)",
    data: { age: 35, sex: 0, cp: 2, trestbps: 118, chol: 190, fbs: 0,
            restecg: 0, thalach: 175, exang: 0, oldpeak: 0.0, slope: 1 }
  }
};

var form = document.getElementById("predictForm");

// ---------- validation ----------
function validateField(id) {
  var input = document.getElementById(id);
  var box = document.getElementById("f_" + id);
  var msg = box.querySelector(".error-msg");
  var value = input.value.trim();
  var error = "";

  if (value === "") {
    error = "This field is required";
  } else if (input.type === "number") {
    var n = parseFloat(value);
    if (isNaN(n)) {
      error = "Enter a valid number";
    } else if (n < parseFloat(input.min) || n > parseFloat(input.max)) {
      error = "Value must be between " + input.min + " and " + input.max;
    }
  }

  msg.innerText = error;
  if (error) box.classList.add("has-error");
  else box.classList.remove("has-error");
  return error === "";
}

FIELDS.forEach(function (id) {
  var el = document.getElementById(id);
  el.addEventListener("blur", function () { validateField(id); });
  el.addEventListener("input", function () {
    if (document.getElementById("f_" + id).classList.contains("has-error")) validateField(id);
  });
});

// ---------- submit ----------
form.addEventListener("submit", function (e) {
  e.preventDefault();
  var formError = document.getElementById("formError");
  formError.style.display = "none";

  var allOk = true;
  FIELDS.forEach(function (id) {
    if (!validateField(id)) allOk = false;
  });
  if (!allOk) {
    formError.innerText = "Please correct the highlighted fields.";
    formError.style.display = "block";
    return;
  }

  var data = {};
  FIELDS.forEach(function (id) { data[id] = document.getElementById(id).value; });

  var btn = document.getElementById("predictBtn");
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span>Predicting...';

  fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data)
  })
    .then(function (res) { return res.json(); })
    .then(function (result) {
      if (result.error) {
        formError.innerText = result.error;
        formError.style.display = "block";
      } else {
        showResult(result);
        saveHistory(data, result);
        showHistory();
      }
    })
    .catch(function () {
      formError.innerText = "Cannot connect to the server. Please check that app.py is running.";
      formError.style.display = "block";
    })
    .finally(function () {
      btn.disabled = false;
      btn.innerText = "Predict";
    });
});

// ---------- show result ----------
function showResult(r) {
  document.getElementById("placeholder").style.display = "none";
  document.getElementById("resultContent").style.display = "block";

  var colors = { Low: "#2e9e5b", Medium: "#f08c00", High: "#d63232" };
  var ring = document.getElementById("ring");
  ring.style.setProperty("--c", colors[r.risk_level]);
  ring.style.setProperty("--p", 0);
  setTimeout(function () { ring.style.setProperty("--p", r.probability); }, 50);

  // count-up animation for the number
  var pv = document.getElementById("probValue"), cur = 0, step = r.probability / 25;
  var t = setInterval(function () {
    cur += step;
    if (cur >= r.probability) { cur = r.probability; clearInterval(t); }
    pv.innerText = cur.toFixed(1) + "%";
  }, 20);

  document.getElementById("meterPin").style.left = Math.min(Math.max(r.probability, 2), 98) + "%";
  document.getElementById("resultCard").className = "card res-" + r.risk_level;
  var v = document.getElementById("verdict");
  v.className = "verdict " + (r.prediction === 1 ? "yes" : "no");
  v.innerText = r.prediction === 1 ? "\u26A0 Positive \u2014 Heart Disease Likely" : "\u2714 Negative \u2014 Heart Disease Unlikely";

  var badge = document.getElementById("levelBadge");
  badge.innerText = r.risk_level + " Risk";
  badge.className = "badge " + r.risk_level;

  document.getElementById("resultMsg").innerText = r.prediction === 1
    ? "The model thinks heart disease is likely."
    : "The model thinks heart disease is not likely.";

  var html = '<h4>Risk factors found in the values</h4>';
  if (r.risk_factors.length === 0) {
    html += '<p class="no-factors">No major risk factor found.</p>';
  } else {
    html += "<ul>";
    r.risk_factors.forEach(function (f) { html += "<li>" + f + "</li>"; });
    html += "</ul>";
  }
  html += '<p class="note" style="font-size:12px;color:#6b7280;margin-top:12px">This is only a prediction. Please consult a doctor.</p>';
  document.getElementById("factors").innerHTML = html;

  // on small screens the result is below the form, so scroll to it
  if (window.innerWidth <= 850) {
    document.getElementById("resultCard").scrollIntoView({ behavior: "smooth" });
  }
}

// ---------- sample + reset ----------
function loadSample(key) {
  var s = SAMPLES[key];
  FIELDS.forEach(function (id) {
    document.getElementById(id).value = s.data[id];
    document.getElementById("f_" + id).classList.remove("has-error");
    document.getElementById("f_" + id).querySelector(".error-msg").innerText = "";
  });
  document.getElementById("formError").style.display = "none";
  var note = document.getElementById("sampleLoaded");
  note.innerText = "\u2714 " + s.label + ". Now click Predict.";
  note.className = "sample-loaded show " + key;
  document.getElementById("samplePos").classList.toggle("active", key === "positive");
  document.getElementById("sampleNeg").classList.toggle("active", key === "negative");
}
document.getElementById("samplePos").addEventListener("click", function () { loadSample("positive"); });
document.getElementById("sampleNeg").addEventListener("click", function () { loadSample("negative"); });

document.getElementById("resetBtn").addEventListener("click", function () {
  form.reset();
  FIELDS.forEach(function (id) {
    document.getElementById("f_" + id).classList.remove("has-error");
  });
  document.getElementById("formError").style.display = "none";
  document.getElementById("sampleLoaded").className = "sample-loaded";
  document.getElementById("samplePos").classList.remove("active");
  document.getElementById("sampleNeg").classList.remove("active");
  document.getElementById("resultCard").className = "card";
  document.getElementById("placeholder").style.display = "block";
  document.getElementById("resultContent").style.display = "none";
});

// ---------- history (saved in the browser using localStorage) ----------
function getHistory() {
  try {
    return JSON.parse(localStorage.getItem("hc_history")) || [];
  } catch (e) {
    return [];
  }
}

function saveHistory(data, result) {
  var list = getHistory();
  list.unshift({
    time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    age: data.age,
    sex: data.sex === "1" ? "M" : "F",
    probability: result.probability,
    level: result.risk_level
  });
  list = list.slice(0, 5);
  try { localStorage.setItem("hc_history", JSON.stringify(list)); } catch (e) {}
}

function showHistory() {
  var list = getHistory();
  var card = document.getElementById("historyCard");
  if (list.length === 0) {
    card.style.display = "none";
    return;
  }
  card.style.display = "block";
  var html = "<tr><th>Time</th><th>Age</th><th>Sex</th><th>Prob.</th><th>Risk</th></tr>";
  list.forEach(function (h) {
    html += "<tr><td>" + h.time + "</td><td>" + h.age + "</td><td>" + h.sex +
            "</td><td>" + h.probability + "%</td><td>" + h.level + "</td></tr>";
  });
  document.getElementById("historyTable").innerHTML = html;
}

document.getElementById("clearHistory").addEventListener("click", function () {
  try { localStorage.removeItem("hc_history"); } catch (e) {}
  showHistory();
});

showHistory();
