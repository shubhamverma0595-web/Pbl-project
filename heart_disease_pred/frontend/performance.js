// ===== Model performance page =====
fetch("/api/metrics")
  .then(function (res) { return res.json(); })
  .then(function (m) {
    showTestCards(m);
    showTable(m);
    showAucBars(m);
    showMatrix(m);
    document.getElementById("dupText").innerText =
      "The csv file has " + m.rows_original_csv + " rows. After removing repeated rows " +
      m.rows_after_cleaning + " rows are left.";
  })
  .catch(function () {
    document.getElementById("cvInfo").innerText = "Could not load metrics. Run train_models.py first.";
  });

function showTestCards(m) {
  var t = m.test_scores;
  var items = [
    ["Accuracy", (t.accuracy * 100).toFixed(1) + "%"],
    ["Precision", (t.precision * 100).toFixed(1) + "%"],
    ["Recall", (t.recall * 100).toFixed(1) + "%"],
    ["ROC-AUC", t.roc_auc.toFixed(3)]
  ];
  var html = "";
  items.forEach(function (i) {
    html += '<div class="card stat"><div class="num">' + i[1] + '</div><div class="label">' + i[0] +
            ' (final model, test set)</div></div>';
  });
  document.getElementById("testCards").innerHTML = html;
}

function showTable(m) {
  document.getElementById("cvInfo").innerText =
    "Average of 5-fold cross validation on " + m.rows_after_cleaning + " patients.";
  var html = "<tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th></tr>";
  m.cross_validation.forEach(function (r) {
    var cls = r.model === m.final_model ? ' class="best"' : "";
    html += "<tr" + cls + "><td>" + r.model + "</td><td>" + r.accuracy.toFixed(3) +
            "</td><td>" + r.precision.toFixed(3) + "</td><td>" + r.recall.toFixed(3) +
            "</td><td>" + r.f1.toFixed(3) + "</td><td>" + r.roc_auc.toFixed(3) + "</td></tr>";
  });
  document.getElementById("cvTable").innerHTML = html;
}

function showAucBars(m) {
  var html = "";
  m.cross_validation.forEach(function (r) {
    html += '<div class="bar-row"><span class="name">' + r.model + '</span>' +
            '<div class="bar-track"><div class="bar-fill" style="width:' + (r.roc_auc * 100) + '%"></div></div>' +
            '<span class="val">' + r.roc_auc.toFixed(3) + '</span></div>';
  });
  document.getElementById("aucBars").innerHTML = html;
}

function showMatrix(m) {
  var c = m.confusion_matrix;
  document.getElementById("cm").innerHTML =
    '<div class="head"></div><div class="head">Predicted: Normal</div><div class="head">Predicted: Disease</div>' +
    '<div class="head">Actual: Normal</div><div class="good"><b>' + c.tn + '</b>True Negative</div><div class="bad"><b>' + c.fp + '</b>False Positive</div>' +
    '<div class="head">Actual: Disease</div><div class="bad"><b>' + c.fn + '</b>False Negative</div><div class="good"><b>' + c.tp + '</b>True Positive</div>';
}
