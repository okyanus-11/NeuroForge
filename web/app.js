const $ = (id) => document.getElementById(id);
let activeVisionDataset = null;
async function refreshLibrary() {
  const host = $("library-list");
  try {
    const response = await fetch("/api/library");
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Could not load library");
    host.replaceChildren();
    for (const [kind, items] of [["models", data.models], ["datasets", data.datasets]]) {
      const heading = document.createElement("strong");
      heading.textContent = kind === "models" ? "Saved models" : "Saved datasets";
      host.appendChild(heading);
      if (!items.length) {
        const empty = document.createElement("p");
        empty.className = "hint";
        empty.textContent = "Nothing saved yet.";
        host.appendChild(empty);
      }
      items.forEach(item => {
        const row = document.createElement("div");
        row.className = "library-item";
        const name = document.createElement("span");
        name.textContent = item.name;
        const load = document.createElement("button");
        load.className = "text-button";
        load.textContent = kind === "models" ? "Load" : "Use";
        load.addEventListener("click", async () => {
          const result = await fetch("/api/library/" + kind + "/" + item.id);
          const record = await result.json();
          if (!result.ok) { host.textContent = record.error; return; }
          if (kind === "models") {
            activeModel = record.model;
            const isMulti = activeModel.format === "neuroforge-multiclass";
            const isVision = activeModel.format === "neuroforge-cnn";
            $("predict").disabled = isVision;
            $("vision-predict").disabled = !isVision;
            $("inspect").disabled = isMulti || isVision;
            $("animate").disabled = isMulti || isVision;
            $("backprop-run").disabled = isMulti || isVision;
            $("boundary-run").disabled = isMulti || isVision;
            $("save-model").disabled = false;
            $("export").disabled = false;
            $("export").onclick = () => {
              const blob = new Blob([JSON.stringify(activeModel, null, 2)], {type: "application/json"});
              const url = URL.createObjectURL(blob);
              const link = document.createElement("a");
              link.href = url; link.download = "neuroforge-model.json"; link.click();
              URL.revokeObjectURL(url);
            };
            if (isMulti) $("predict-input").value = "0.5,0.5";
            if (!isVision) drawNetwork({architecture: activeModel.layer_sizes, weights: activeModel.weights, model: activeModel});
            $("predict-result").textContent = isVision
              ? "Loaded CNN image classifier. Choose an image below to classify it."
              : "Loaded " + item.name + ". Enter an input and run a prediction.";
          } else if (record.task === "image_classification") {
            activeVisionDataset = {images: record.inputs, labels: record.targets, image_size: record.image_size};
            $("vision-files").value = "";
            $("vision-results").textContent = "Loaded " + record.rows + " images across " + record.classes.join(", ") + ". Train the CNN when ready.";
          } else if (record.task === "regression") {
            $("regression-csv").value = ["x1,x2,target", ...record.inputs.map((x, i) => [...x, record.targets[i][0]].join(","))].join("\n");
          } else if (record.task === "multiclass") {
            $("multi-dataset").value = "custom";
            $("multi-custom").hidden = false;
            $("multi-csv").value = ["x1,x2,class", ...record.inputs.map((x, i) => [...x, record.targets[i]].join(","))].join("\n");
          } else {
            $("dataset").value = "custom";
            $("custom-dataset").hidden = false;
            $("csv-data").value = ["x1,x2,target", ...record.inputs.map((x, i) => [...x, record.targets[i][0]].join(","))].join("\n");
          }
        });
        const remove = document.createElement("button");
        remove.className = "text-button";
        remove.textContent = "Delete";
        remove.addEventListener("click", async () => {
          const result = await fetch("/api/library/" + kind + "/" + item.id, {method: "DELETE"});
          if (!result.ok) { const error = await result.json(); host.textContent = error.error; return; }
          refreshLibrary();
        });
        row.append(name, load, remove);
        host.appendChild(row);
      });
    }
  } catch (error) { host.textContent = error.message; }
}

async function saveLibraryItem(kind, payload) {
  const response = await fetch("/api/library/" + kind, {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify(payload)
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Save failed");
  await refreshLibrary();
  return data;
}

$("save-model").addEventListener("click", async () => {
  if (!activeModel) return;
  try {
    const name = $("library-name").value.trim() || "Untitled model";
    await saveLibraryItem("models", {name, model: activeModel});
    $("message").textContent = "Model saved in your local NeuroForge library.";
  } catch (error) { $("message").textContent = error.message; }
});

$("save-dataset").addEventListener("click", async () => {
  if ($("dataset").value !== "custom") {
    $("message").textContent = "Choose Custom CSV dataset and load your data first.";
    return;
  }
  try {
    const data = parseCustomCSV();
    const name = $("library-name").value.trim() || "Untitled dataset";
    await saveLibraryItem("datasets", {name, inputs: data.custom_inputs, targets: data.custom_targets, task: "binary"});
    $("message").textContent = "Dataset saved in your local NeuroForge library.";
  } catch (error) { $("message").textContent = error.message; }
});

async function refreshExperimentHistory() {
  const host = $("experiment-history");
  if (!host) return;
  try {
    const response = await fetch("/api/experiments");
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Could not load experiment history");
    host.replaceChildren();
    if (!data.experiments.length) {
      host.textContent = "No experiments recorded yet. Training runs are saved automatically.";
      return;
    }
    data.experiments.slice(0, 12).forEach(item => {
      const row = document.createElement("div");
      row.className = "library-item";
      const name = document.createElement("span");
      name.textContent = item.name + (item.task ? " · " + item.task : "");
      const view = document.createElement("button");
      view.className = "text-button"; view.textContent = "Details";
      view.addEventListener("click", async () => {
        const result = await fetch("/api/experiments/" + item.id);
        const record = await result.json();
        const details = document.createElement("pre");
        details.className = "experiment-details";
        details.textContent = JSON.stringify({config: record.config, metrics: record.metrics}, null, 2);
        host.querySelectorAll(".experiment-details,.experiment-load").forEach(node => node.remove());
        row.after(details);
        if (record.model) {
          const restore = document.createElement("button");
          restore.className = "text-button experiment-load";
          restore.textContent = "Load this run's model";
          restore.addEventListener("click", () => {
            activeModel = record.model;
            const isVision = activeModel.format === "neuroforge-cnn";
            const isMulti = activeModel.format === "neuroforge-multiclass";
            $("save-model").disabled = false;
            $("export").disabled = false;
            $("export").onclick = () => {
              const blob = new Blob([JSON.stringify(activeModel, null, 2)], {type: "application/json"});
              const url = URL.createObjectURL(blob);
              const link = document.createElement("a");
              link.href = url; link.download = "neuroforge-model.json"; link.click();
              URL.revokeObjectURL(url);
            };
            $("predict").disabled = isVision;
            $("vision-predict").disabled = !isVision;
            $("inspect").disabled = isVision || isMulti;
            $("animate").disabled = isVision || isMulti;
            $("backprop-run").disabled = isVision || isMulti;
            $("boundary-run").disabled = isVision || isMulti;
            if (!isVision) drawNetwork({architecture: activeModel.layer_sizes, weights: activeModel.weights, model: activeModel});
            $("predict-result").textContent = "Restored model from experiment: " + item.name;
            $("vision-predict-result").textContent = "Restored CNN from experiment: " + item.name;
          });
          details.after(restore);
        }
      });
      const remove = document.createElement("button");
      remove.className = "text-button"; remove.textContent = "Delete";
      remove.addEventListener("click", async () => {
        await fetch("/api/experiments/" + item.id, {method: "DELETE"});
        refreshExperimentHistory();
      });
      row.append(name, view, remove); host.appendChild(row);
    });
  } catch (error) { host.textContent = error.message; }
}

refreshLibrary();
refreshExperimentHistory();


const trainButton = $("train");
let importedModel = null;
let activeModel = null;
let trainingSamples = [];

$("optimizer").addEventListener("change", () => {
  const defaults = {sgd: "0.8", momentum: "0.1", adam: "0.03"};
  $("rate").value = defaults[$("optimizer").value];
  $("rate-value").textContent = Number($("rate").value).toFixed(3);
});

$("rate").addEventListener("input", () => {
  $("rate-value").textContent = Number($("rate").value).toFixed(3);
});

$("dataset").addEventListener("change", () => {
  $("custom-dataset").hidden = $("dataset").value !== "custom";
});

$("csv-file").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (file) $("csv-data").value = await file.text();
});

$("sample-csv").addEventListener("click", () => {
  $("csv-data").value = "x1,x2,target\n0,0,0\n0,1,1\n1,0,1\n1,1,0";
});

$("model-file").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  try {
    importedModel = JSON.parse(await file.text());
    if (!["neuroforge-model", "neuroforge-multiclass", "neuroforge-cnn"].includes(importedModel.format)) throw new Error("This is not a NeuroForge model file.");
    activeModel = importedModel;
    $("save-model").disabled = false;
    const isMulti = importedModel.format === "neuroforge-multiclass";
    const isVision = importedModel.format === "neuroforge-cnn";
    $("predict").disabled = isVision;
    $("vision-predict").disabled = !isVision;
    $("inspect").disabled = isMulti || isVision;
    $("animate").disabled = isMulti || isVision;
    $("backprop-run").disabled = isMulti || isVision;
    $("boundary-run").disabled = isMulti || isVision;
    $("save-model").disabled = false;
    $("export").disabled = false;
    trainingSamples = [];
    if (!isVision) {
      $("backprop-input").value = (importedModel.layer_sizes[0] === 2 ? "0,1" : Array(importedModel.layer_sizes[0]).fill("0").join(","));
      $("backprop-target").value = Array(importedModel.layer_sizes[importedModel.layer_sizes.length - 1]).fill("1").join(",");
    }
    $("predict-result").className = "message";
    $("predict-result").textContent = isVision ? "CNN loaded. Choose an image to classify it." : "Model loaded. Enter inputs and run a prediction.";
  } catch (error) {
    importedModel = null;
    activeModel = null;
    $("predict").disabled = true;
    $("inspect").disabled = true;
    $("animate").disabled = true;
    $("backprop-run").disabled = true;
    $("boundary-run").disabled = true;
    $("predict-result").className = "message error";
    $("predict-result").textContent = error.message;
  }
});

$("predict").addEventListener("click", async () => {
  if (!activeModel) return;
  const cells = $("predict-input").value.split(",").map(value => value.trim());
  const inputs = cells.map(Number);
  if (cells.some(value => value === "") || !inputs.every(Number.isFinite)) {
    $("predict-result").className = "message error";
    $("predict-result").textContent = "Enter comma-separated finite numbers.";
    return;
  }
  const button = $("predict");
  button.disabled = true;
  $("predict-result").className = "message";
  $("predict-result").textContent = "Running inference…";
  try {
    const isMulti = activeModel.format === "neuroforge-multiclass";
    const response = await fetch(isMulti ? "/api/predict-multiclass" : "/api/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({model: activeModel, inputs})
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Prediction failed");
    $("predict-result").textContent = isMulti
      ? "Predicted class: " + data.predicted_class + " · probabilities: " + data.probabilities.map(value => (value * 100).toFixed(1) + "%").join(", ")
      : "Output: " + data.output.map(value => value.toFixed(6)).join(", ") +
        "  ·  Architecture: " + data.architecture.join(" — ");
  } catch (error) {
    $("predict-result").className = "message error";
    $("predict-result").textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

async function inspectInput() {
  if (!activeModel) return;
  const cells = $("trace-input").value.split(",").map(value => value.trim());
  const inputs = cells.map(Number);
  if (cells.some(value => value === "") || !inputs.every(Number.isFinite)) {
    $("trace-output").textContent = "Enter finite comma-separated input values.";
    return;
  }

  const button = $("inspect");
  button.disabled = true;
  $("trace-output").textContent = "Tracing signals through the network…";
  try {
    const response = await fetch("/api/inspect", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({model: activeModel, inputs})
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Inspection failed");

    const container = $("trace-output");
    container.replaceChildren();
    data.trace.forEach(layer => {
      const section = document.createElement("article");
      section.className = "trace-layer";
      const heading = document.createElement("div");
      heading.className = "trace-layer-heading";
      const title = document.createElement("strong");
      title.textContent = layer.kind === "input" ? "Input layer"
        : layer.kind === "output" ? "Output layer" : "Hidden layer " + layer.index;
      const badge = document.createElement("span");
      badge.textContent = layer.activation;
      heading.append(title, badge);
      section.appendChild(heading);

      const neurons = document.createElement("div");
      neurons.className = "trace-neurons";
      layer.values.forEach((value, index) => {
        const card = document.createElement("div");
        card.className = "trace-neuron";
        const name = document.createElement("small");
        name.textContent = layer.kind === "input" ? "INPUT " + (index + 1) : "NEURON " + (index + 1);
        const output = document.createElement("b");
        output.textContent = value.toFixed(6);
        card.append(name, output);
        if (layer.weighted_sums) {
          const sum = document.createElement("span");
          sum.textContent = "weighted sum z = " + layer.weighted_sums[index].toFixed(6);
          card.appendChild(sum);
        }
        neurons.appendChild(card);
      });
      section.appendChild(neurons);
      container.appendChild(section);
    });
  } catch (error) {
    $("trace-output").textContent = error.message;
  } finally {
    button.disabled = false;
  }
}

$("inspect").addEventListener("click", inspectInput);

async function generateDecisionBoundary() {
  if (!activeModel || activeModel.layer_sizes[0] !== 2 || activeModel.layer_sizes.at(-1) !== 1) {
    $("boundary-status").textContent = "Decision maps currently require a model with two inputs and one output.";
    return;
  }
  const button = $("boundary-run");
  button.disabled = true;
  $("boundary-status").textContent = "Evaluating the input space…";
  try {
    const samples = trainingSamples.length ? trainingSamples : [[0,0],[0,1],[1,0],[1,1]];
    const minX = Math.min(...samples.map(p => p[0])), maxX = Math.max(...samples.map(p => p[0]));
    const minY = Math.min(...samples.map(p => p[1])), maxY = Math.max(...samples.map(p => p[1]));
    const padX = Math.max((maxX - minX) * 0.12, 0.1), padY = Math.max((maxY - minY) * 0.12, 0.1);
    const bounds = {x0:minX-padX, x1:maxX+padX, y0:minY-padY, y1:maxY+padY};
    const grid = 42, points = [];
    for (let row=0; row<grid; row++) for (let col=0; col<grid; col++) {
      points.push([
        bounds.x0 + (col + .5) / grid * (bounds.x1 - bounds.x0),
        bounds.y1 - (row + .5) / grid * (bounds.y1 - bounds.y0)
      ]);
    }
    const response = await fetch("/api/predict-batch", {
      method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({model:activeModel, inputs:points})
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Decision map failed");
    const canvas = $("boundary"), ctx = canvas.getContext("2d"), cell = canvas.width / grid;
    data.predictions.forEach((prediction,index) => {
      const confidence = Math.max(0,Math.min(1,prediction[0]));
      const col=index%grid, row=Math.floor(index/grid);
      const shade=Math.round(35+confidence*100);
      ctx.fillStyle = "rgb(" + Math.round(18+confidence*28) + "," + shade + "," + Math.round(42+confidence*95) + ")";
      ctx.fillRect(col*cell,row*cell,Math.ceil(cell),Math.ceil(cell));
    });
    trainingSamples.forEach((sample,index) => {
      const x=(sample[0]-bounds.x0)/(bounds.x1-bounds.x0)*canvas.width;
      const y=(bounds.y1-sample[1])/(bounds.y1-bounds.y0)*canvas.height;
      const target = window.trainingTargets?.[index] ?? 0;
      ctx.beginPath(); ctx.arc(x,y,6,0,Math.PI*2);
      ctx.fillStyle = target >= .5 ? "#e9fbff" : "#fff0d9";
      ctx.fill(); ctx.lineWidth=2; ctx.strokeStyle="#09101e"; ctx.stroke();
    });
    $("boundary-status").textContent = "Map generated from " + points.length.toLocaleString() + " model predictions. Each dot is a training example.";
  } catch (error) {
    $("boundary-status").className = "message error";
    $("boundary-status").textContent = error.message;
  } finally {
    button.disabled = false;
  }
}
$("boundary-run").addEventListener("click", generateDecisionBoundary);

const wait = ms => new Promise(resolve => setTimeout(resolve, ms));

$("animate").addEventListener("click", async () => {
  if (!activeModel) return;
  const button = $("animate");
  button.disabled = true;
  try {
    await inspectInput();
    const svg = $("network");
    const layers = activeModel.layer_sizes.length;
    const neurons = [...svg.querySelectorAll(".network-neuron")];
    const edges = [...svg.querySelectorAll(".network-edge")];
    const clear = () => {
      neurons.forEach(node => node.classList.remove("signal-active"));
      edges.forEach(edge => edge.classList.remove("signal-active"));
    };
    clear();
    for (let layer = 0; layer < layers; layer++) {
      neurons.filter(node => Number(node.dataset.layer) === layer)
        .forEach(node => node.classList.add("signal-active"));
      if (layer < layers - 1) {
        const wave = edges.filter(edge => Number(edge.dataset.sourceLayer) === layer);
        wave.forEach(edge => edge.classList.add("signal-active"));
        await wait(650);
        wave.forEach(edge => edge.classList.remove("signal-active"));
      } else {
        await wait(700);
      }
    }
    clear();
  } finally {
    button.disabled = false;
  }
});

$("backprop-run").addEventListener("click", async () => {
  if (!activeModel) return;
  const parse = id => $(id).value.split(",").map(value => value.trim());
  const inputCells = parse("backprop-input"), targetCells = parse("backprop-target");
  const inputs = inputCells.map(Number), targets = targetCells.map(Number);
  if (inputCells.some(value => value === "") || targetCells.some(value => value === "") ||
      !inputs.every(Number.isFinite) || !targets.every(Number.isFinite)) {
    $("backprop-output").textContent = "Enter finite comma-separated numbers.";
    return;
  }
  const button = $("backprop-run");
  button.disabled = true;
  $("backprop-output").textContent = "Calculating the error and updating weights…";
  try {
    const response = await fetch("/api/learn-step", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({model: activeModel, inputs, targets})
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Learning step failed");
    activeModel = data.model;
    const output = $("backprop-output");
    output.replaceChildren();
    const summary = document.createElement("article");
    summary.className = "trace-layer";
    const title = document.createElement("strong");
    title.textContent = "1. Compare the guess with the correct answer";
    const detail = document.createElement("p");
    detail.className = "hint";
    detail.textContent = "Guess: " + data.prediction_before.map(v => v.toFixed(5)).join(", ") +
      " · Correct answer: " + data.target.join(", ") + " · Error (loss): " + data.loss.toFixed(6);
    summary.append(title, detail);
    output.appendChild(summary);
    const explanation = document.createElement("p");
    explanation.className = "hint backprop-explain";
    explanation.textContent = "2. Send the error signal backward. Each neuron's signal tells it how much it contributed to the mistake. 3. Adjust its weights a little. The learning rate controls the size of that adjustment.";
    output.appendChild(explanation);
    data.layers.forEach(layer => {
      const card = document.createElement("article");
      card.className = "trace-layer";
      const heading = document.createElement("strong");
      heading.textContent = "Layer " + layer.layer + " · error signals and weight changes";
      card.appendChild(heading);
      layer.neurons.forEach(neuron => {
        const row = document.createElement("p");
        row.className = "hint backprop-neuron";
        row.textContent = "Neuron " + neuron.neuron + " · error signal " + neuron.error_signal.toFixed(6) +
          " · weights: [" + neuron.weights_before.map(v => v.toFixed(4)).join(", ") + "] → [" +
          neuron.weights_after.map(v => v.toFixed(4)).join(", ") + "]";
        card.appendChild(row);
      });
      output.appendChild(card);
    });
    drawNetwork({architecture: data.model.layer_sizes, weights: data.model.weights});
    const done = document.createElement("p");
    done.className = "hint";
    done.textContent = "Step complete. The updated model is now active. Run it again to practise another step.";
    output.appendChild(done);
  } catch (error) {
    $("backprop-output").textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

function svgElement(name, attrs = {}) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", name);
  Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));
  return node;
}

function drawNetwork(data) {
  const svg = $("network");
  svg.replaceChildren();
  const top = 35, bottom = 285;
  const sizes = data.architecture;
  const xPositions = sizes.map((_, i) => 80 + i * (560 / (sizes.length - 1)));
  const positions = sizes.map((count, layer) => {
    const gap = (bottom - top) / Math.max(count - 1, 1);
    return Array.from({length: count}, (_, i) => ({
      x: xPositions[layer],
      y: count === 1 ? 160 : top + i * gap
    }));
  });

  if (data.model?.residual) {
    for (let layer = 0; layer < sizes.length - 2; layer++) {
      if (sizes[layer] !== sizes[layer + 1]) continue;
      for (let neuron = 0; neuron < sizes[layer]; neuron++) {
        const a = positions[layer][neuron], b = positions[layer + 1][neuron];
        const skip = svgElement("line", {
          x1: a.x, y1: a.y, x2: b.x, y2: b.y,
          stroke: "#f0c674", "stroke-width": 2, "stroke-dasharray": "5 4",
          opacity: 0.9, class: "network-skip-edge"
        });
        const title = svgElement("title");
        title.textContent = "Residual identity skip connection";
        skip.appendChild(title);
        svg.appendChild(skip);
      }
    }
  }

  for (let layer = 0; layer < data.weights.length; layer++) {
    data.weights[layer].forEach((row, destination) => {
      row.forEach((weight, source) => {
        const a = positions[layer][source], b = positions[layer + 1][destination];
        const line = svgElement("line", {
          x1: a.x, y1: a.y, x2: b.x, y2: b.y,
          stroke: weight >= 0 ? "#52d6d0" : "#ff7185",
          "stroke-width": Math.max(1, Math.min(5, Math.abs(weight) * 3)),
          opacity: .35 + Math.min(.55, Math.abs(weight) * .35),
          "data-source-layer": layer,
          "data-source-neuron": source,
          "data-destination-neuron": destination,
          class: "network-edge"
        });
        const title = svgElement("title");
        title.textContent = "Weight: " + weight.toFixed(4);
        line.appendChild(title);
        svg.appendChild(line);
      });
    });
  }

  positions.forEach((layer, layerIndex) => layer.forEach((point, neuronIndex) => {
    const circle = svgElement("circle", {
      cx: point.x, cy: point.y,
      r: layerIndex === 0 || layerIndex === positions.length - 1 ? 17 : 13,
      fill: layerIndex === 0 ? "#263d67" : layerIndex === positions.length - 1 ? "#254e54" : "#26345a",
      stroke: layerIndex === 0 ? "#789aff" : layerIndex === positions.length - 1 ? "#52d6d0" : "#8298ff",
      "stroke-width": 2,
      "data-layer": layerIndex,
      "data-neuron": neuronIndex,
      class: "network-neuron"
    });
    const label = svgElement("text", {
      x: point.x, y: point.y + 4, "text-anchor": "middle",
      fill: "#edf3ff", "font-size": 10, "font-weight": 700
    });
    label.textContent = layerIndex === 0 ? "x" + (neuronIndex + 1)
      : layerIndex === positions.length - 1 ? "y"
      : "h" + (neuronIndex + 1);
    svg.append(circle, label);
  }));

  $("architecture").textContent = sizes.join(" — ");
  const labels = $("layer-labels");
  labels.replaceChildren();
  sizes.forEach((_, index) => {
    const item = document.createElement("span");
    item.textContent = index === 0 ? "INPUT"
      : index === sizes.length - 1 ? "OUTPUT"
      : "HIDDEN " + index;
    labels.appendChild(item);
  });
}

function drawChart(history) {
  const canvas = $("chart"), ctx = canvas.getContext("2d");
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth, height = 150;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  ctx.scale(ratio, ratio);
  ctx.clearRect(0, 0, width, height);
  const pad = {left: 42, right: 12, top: 12, bottom: 24};
  const max = Math.max(...history, 0.001);

  ctx.strokeStyle = "#263653";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad.top + (height - pad.top - pad.bottom) * i / 4;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(width - pad.right, y);
    ctx.stroke();
    ctx.fillStyle = "#8494b1";
    ctx.font = "10px system-ui";
    ctx.fillText((max * (1 - i / 4)).toFixed(3), 2, y + 3);
  }

  ctx.beginPath();
  history.forEach((value, index) => {
    const x = pad.left + (width - pad.left - pad.right) * index / Math.max(1, history.length - 1);
    const y = pad.top + (height - pad.top - pad.bottom) * (1 - value / max);
    if (index === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = "#69d4d0";
  ctx.lineWidth = 2.5;
  ctx.stroke();
  ctx.lineTo(width - pad.right, height - pad.bottom);
  ctx.lineTo(pad.left, height - pad.bottom);
  ctx.closePath();
  ctx.fillStyle = "rgba(82,214,208,.08)";
  ctx.fill();
  ctx.fillStyle = "#8494b1";
  ctx.font = "10px system-ui";
  ctx.fillText("TRAINING PROGRESS →", pad.left, height - 5);
}

function showResults(data) {
  const body = $("results");
  body.replaceChildren();
  let correct = 0;

  data.predictions.forEach((prediction, index) => {
    const expected = data.targets[index];
    const isCorrect = (prediction >= .5) === (expected >= .5);
    if (isCorrect) correct++;

    const row = document.createElement("tr");
    [data.inputs[index][0], data.inputs[index][1], expected.toFixed(0), prediction.toFixed(4)]
      .forEach(value => {
        const cell = document.createElement("td");
        cell.textContent = value;
        row.appendChild(cell);
      });

    const result = document.createElement("td");
    result.textContent = isCorrect ? "✓ CORRECT" : "✕ INCORRECT";
    result.className = isCorrect ? "good" : "bad";
    row.appendChild(result);
    body.appendChild(row);
  });

  $("accuracy").textContent = Math.round(data.metrics.accuracy * 100) + "%";
  $("precision").textContent = (data.metrics.precision * 100).toFixed(1) + "%";
  $("recall").textContent = (data.metrics.recall * 100).toFixed(1) + "%";
  $("f1-score").textContent = (data.metrics.f1 * 100).toFixed(1) + "%";
  $("confusion-summary").textContent = "Confusion matrix — TP: " + data.metrics.true_positive + " · TN: " + data.metrics.true_negative + " · FP: " + data.metrics.false_positive + " · FN: " + data.metrics.false_negative + ". Metrics are calculated on the training dataset.";
  $("loss-label").textContent = data.model.loss === "binary_cross_entropy" ? "BINARY CROSS-ENTROPY" : "MEAN SQUARED ERROR";
  const heldOut = ["validation", "test"].filter(name => data.evaluation?.[name]);
  $("evaluation-summary").textContent = heldOut.length
    ? heldOut.map(name => name.toUpperCase() + " — accuracy " + (data.evaluation[name].accuracy * 100).toFixed(1) +
      "% · F1 " + (data.evaluation[name].f1 * 100).toFixed(1) + "% · n=" + data.split_sizes[name]).join("   |   ")
    : "No held-out split for this tiny dataset. Use a custom CSV with at least 20 rows to measure generalization.";
}

function parseCustomCSV() {
  const lines = $("csv-data").value.trim().split(/\r?\n/).filter(line => line.trim());
  if (lines.length && lines[0].replace(/\s/g, "").toLowerCase() === "x1,x2,target") {
    lines.shift();
  }

  const rows = lines.map((line, index) => {
    const cells = line.split(",").map(value => value.trim());
    const values = cells.map(value => Number(value));
    if (values.length !== 3 || cells.some(value => value === "") || !values.every(Number.isFinite)) {
      throw new Error("CSV row " + (index + 1) + " must contain three finite numbers: x1,x2,target");
    }
    return values;
  });

  if (rows.length < 2 || rows.length > 2000) {
    throw new Error("CSV needs between 2 and 2000 data rows.");
  }

  return {
    custom_inputs: rows.map(row => row.slice(0, 2)),
    custom_targets: rows.map(row => [row[2]])
  };
}





function parseMultiCSV() {
  const lines = $("multi-csv").value.trim().split(/\r?\n/).filter(line => line.trim());
  if (lines.length && lines[0].replace(/\s/g, "").toLowerCase() === "x1,x2,class") lines.shift();
  const rows = lines.map((line, index) => {
    const cells = line.split(",").map(value => value.trim());
    const values = cells.map(Number);
    if (values.length !== 3 || cells.some(value => value === "") || !values.every(Number.isFinite)) {
      throw new Error("CSV row " + (index + 1) + " must contain x1,x2,class as finite numbers.");
    }
    return values;
  });
  if (rows.length < 10 || rows.length > 2000) throw new Error("Multi-class CSV needs 10 to 2000 rows.");
  if (new Set(rows.map(row => row[2])).size < 3) throw new Error("Include at least three different class labels.");
  return {custom_inputs: rows.map(row => row.slice(0, 2)), custom_labels: rows.map(row => row[2])};
}

$("multi-dataset").addEventListener("change", () => {
  $("multi-custom").hidden = $("multi-dataset").value !== "custom";
});

$("multi-train").addEventListener("click", async () => {
  const button = $("multi-train"), host = $("multi-results");
  button.disabled = true;
  host.textContent = "Training a model that can choose between three categories…";
  try {
    const layers = $("multi-layers").value.split(",").map(value => Number(value.trim()));
    if (layers.some(value => !Number.isInteger(value) || value < 1 || value > 64)) {
      throw new Error("Hidden layers must be comma-separated whole numbers from 1 to 64.");
    }
    const customData = $("multi-dataset").value === "custom" ? parseMultiCSV() : {};
    const response = await fetch("/api/train-multiclass", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({dataset: $("multi-dataset").value, ...customData,
        epochs: Number($("multi-epochs").value), hidden_layers: layers,
        learning_rate: Number($("multi-rate").value)})
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Multi-class training failed");
    host.replaceChildren();
    const summary = document.createElement("p");
    summary.className = "hint";
    summary.textContent = "Finished training · " + data.architecture.join(" → ") +
      " · final loss " + data.loss.toFixed(4);
    host.appendChild(summary);
    for (const name of ["train", "validation", "test"]) {
      const score = data.evaluation[name];
      if (!score) continue;
      const line = document.createElement("p");
      line.textContent = name.toUpperCase() + " accuracy: " + (score.accuracy * 100).toFixed(1) +
        "% · samples: " + score.sample_count;
      host.appendChild(line);
    }
    const matrixTitle = document.createElement("strong");
    matrixTitle.textContent = "Test confusion matrix (rows = actual class, columns = predicted class)";
    host.appendChild(matrixTitle);
    const test = data.evaluation.test;
    const matrix = document.createElement("pre");
    matrix.textContent = test.confusion_matrix.map((row, i) =>
      "Class " + data.class_labels[i] + ": " + row.join("   ")).join("\n");
    host.appendChild(matrix);
    activeModel = data.model;
    $("save-model").disabled = false;
    $("export").disabled = false;
    $("export").onclick = () => {
      const blob = new Blob([JSON.stringify(activeModel, null, 2)], {type: "application/json"});
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url; link.download = "neuroforge-model.json"; link.click();
      URL.revokeObjectURL(url);
    };
    $("inspect").disabled = true;
    $("animate").disabled = true;
    $("backprop-run").disabled = true;
    $("boundary-run").disabled = true;
    drawNetwork({architecture: data.architecture, weights: data.model.weights});
    $("predict-input").value = "0.5,0.5";
    $("predict").disabled = false;
    $("predict-result").textContent = "Multi-class model is active. Try predicting a class above.";
    const note = document.createElement("p");
    note.className = "hint";
    note.textContent = "This is a separate multi-class trainer. Its model uses a softmax output so all class probabilities add up to 100%.";
    host.appendChild(note);
    await refreshExperimentHistory();
  } catch (error) {
    host.textContent = error.message;
  } finally { button.disabled = false; }
});

$("sweep").addEventListener("click", async () => {
  const button = $("sweep");
  button.disabled = true;
  $("experiment-results").textContent = "Testing 15 combinations. This may take a little while…";
  try {
    let customData = {};
    if ($("dataset").value === "custom") customData = parseCustomCSV();
    const response = await fetch("/api/sweep", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        dataset: $("dataset").value,
        hidden_layers: $("layers").value.split(",").map(value => Number(value.trim())),
        hidden_activation: $("activation").value,
        epochs: Math.min(Number($("epochs").value), 5000),
        batch_size: Number($("batch-size").value),
        learning_rate: Number($("rate").value),
        l2: Number($("l2").value),
        loss: $("loss-function").value,
        ...customData
      })
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Sweep failed");
    $("experiment-results").replaceChildren();
    const intro = document.createElement("p");
    intro.textContent = "Best combinations first · " + data.results.length + " runs · rates: " + data.rates_tested.join(", ");
    $("experiment-results").appendChild(intro);
    data.results.slice(0, 8).forEach((item, index) => {
      const line = document.createElement("p");
      const score = item.metrics[data.score_partition];
      line.textContent = (index + 1) + ". " + item.optimizer.toUpperCase() +
        " · learning rate " + item.learning_rate + " · loss " + item.final_loss.toFixed(5) +
        (score ? " · " + data.score_partition + " F1 " + (score.f1 * 100).toFixed(1) + "%" : "");
      $("experiment-results").appendChild(line);
    });
  } catch (error) {
    $("experiment-results").className = "message error";
    $("experiment-results").textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

$("compare").addEventListener("click", async () => {
  const button = $("compare");
  button.disabled = true;
  $("experiment-results").textContent = "Training three comparable models…";
  try {
    let customData = {};
    if ($("dataset").value === "custom") customData = parseCustomCSV();
    const response = await fetch("/api/experiment", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        dataset: $("dataset").value,
        hidden_layers: $("layers").value.split(",").map(value => Number(value.trim())),
        hidden_activation: $("activation").value,
        epochs: Math.min(Number($("epochs").value), 10000),
        batch_size: Number($("batch-size").value),
        learning_rate: Number($("rate").value),
        l2: Number($("l2").value),
        loss: $("loss-function").value,
        ...customData
      })
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Experiment failed");
    $("experiment-results").textContent = data.results.map(item => {
      const score = item.metrics.test || item.metrics.validation || item.metrics.train;
      const kind = item.metrics.test ? "TEST" : item.metrics.validation ? "VALIDATION" : "TRAIN";
      return item.optimizer.toUpperCase() + " · loss " + item.final_loss.toFixed(5) +
        " · " + kind + " accuracy " + (score.accuracy * 100).toFixed(1) + "% · F1 " +
        (score.f1 * 100).toFixed(1) + "%";
    }).join("   |   ");
  } catch (error) {
    $("experiment-results").className = "message error";
    $("experiment-results").textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

trainButton.addEventListener("click", async () => {
  trainButton.disabled = true;
  trainButton.textContent = "Training…";
  $("message").className = "message";
  $("message").textContent = "The network is learning. Crunching the numbers…";

  try {
    let customData = {};
    if ($("dataset").value === "custom") customData = parseCustomCSV();

    const response = await fetch("/api/train", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        dataset: $("dataset").value,
        hidden_layers: $("layers").value.split(",").map(value => Number(value.trim())),
        hidden_activation: $("activation").value,
        residual: $("residual-architecture").checked,
        epochs: Number($("epochs").value),
        learning_rate: Number($("rate").value),
        optimizer: $("optimizer").value,
        loss: $("loss-function").value,
        batch_size: Number($("batch-size").value),
        l2: Number($("l2").value),
        ...customData
      })
    });

    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Training failed");

    activeModel = data.model;
    $("save-model").disabled = false;
    trainingSamples = data.inputs;
    window.trainingTargets = data.targets;
    $("boundary-run").disabled = false;
    $("boundary-status").className = "message";
    $("inspect").disabled = false;
    $("animate").disabled = false;
    $("backprop-run").disabled = false;
    $("predict").disabled = false;
    $("predict-input").value = data.inputs[0].join(",");
    $("predict-result").textContent = "Model trained. Enter any input values and run a prediction.";
    $("trace-input").value = data.inputs[0].join(",");
    $("backprop-input").value = data.inputs[0].join(",");
    $("backprop-target").value = data.targets[0].toString();
    drawNetwork(data);
    drawChart(data.history);
    showResults(data);
    await generateDecisionBoundary();

    $("export").disabled = false;
    $("export").onclick = () => {
      const blob = new Blob([JSON.stringify(data.model, null, 2)], {type: "application/json"});
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "neuroforge-model.json";
      link.click();
      URL.revokeObjectURL(url);
    };

    $("loss").textContent = data.loss.toFixed(6);
    $("epoch-count").textContent = Number($("epochs").value).toLocaleString();
    $("message").textContent = "Training complete. Hover over a connection to inspect its weight.";
    await refreshExperimentHistory();
  } catch (error) {
    $("message").className = "message error";
    $("message").textContent = error.message;
  } finally {
    trainButton.disabled = false;
    trainButton.innerHTML = "<span>▶</span> Train network";
  }
});


function parseRegressionCSV() {
  const lines = $("regression-csv").value.trim().split(/\r?\n/).filter(line => line.trim());
  if (lines[0]?.replace(/\s/g, "").toLowerCase() === "x1,x2,target") lines.shift();
  const rows = lines.map((line, index) => {
    const cells = line.split(",").map(value => value.trim());
    const values = cells.map(Number);
    if (cells.length !== 3 || cells.some(value => value === "") || !values.every(Number.isFinite)) {
      throw new Error("CSV row " + (index + 1) + " must contain three finite numbers: x1,x2,target.");
    }
    return values;
  });
  if (rows.length < 10 || rows.length > 2000) throw new Error("Regression CSV needs 10 to 2000 rows.");
  return {custom_inputs: rows.map(row => row.slice(0, 2)), custom_targets: rows.map(row => [row[2]])};
}

$("regression-train").addEventListener("click", async () => {
  const button = $("regression-train"), host = $("regression-results");
  button.disabled = true;
  host.textContent = "Training regression model…";
  try {
    const data = parseRegressionCSV();
    const layers = $("regression-layers").value.split(",").map(value => Number(value.trim()));
    if (layers.some(value => !Number.isInteger(value) || value < 1 || value > 64)) {
      throw new Error("Hidden layers must be comma-separated whole numbers from 1 to 64.");
    }
    const response = await fetch("/api/train-regression", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({...data, hidden_layers: layers,
        epochs: Number($("regression-epochs").value),
        learning_rate: Number($("regression-rate").value),
        batch_size: Number($("regression-batch").value),
        residual: $("regression-residual").checked})
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Regression training failed");
    activeModel = result.model;
    $("save-model").disabled = false;
    $("export").disabled = false;
    $("predict").disabled = false;
    $("inspect").disabled = false;
    $("animate").disabled = false;
    $("backprop-run").disabled = false;
    $("boundary-run").disabled = true;
    $("predict-input").value = data.custom_inputs[0].join(",");
    $("predict-result").textContent = "Regression model active. Predictions are continuous numbers.";
    $("export").onclick = () => {
      const blob = new Blob([JSON.stringify(activeModel, null, 2)], {type: "application/json"});
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url; link.download = "neuroforge-regression-model.json"; link.click();
      URL.revokeObjectURL(url);
    };
    drawNetwork({architecture: result.architecture, weights: result.model.weights, model: result.model});
    drawChart(result.history);
    host.replaceChildren();
    const title = document.createElement("p");
    title.textContent = "Training complete · final MSE: " + result.loss.toFixed(5);
    host.appendChild(title);
    for (const name of ["train", "validation", "test"]) {
      const score = result.evaluation[name];
      if (!score) continue;
      const line = document.createElement("p");
      line.textContent = name.toUpperCase() + " · MAE " + score.mae.toFixed(4) +
        " · RMSE " + score.rmse.toFixed(4) + " · R² " + score.r2.toFixed(4) +
        " · " + score.sample_count + " samples";
      host.appendChild(line);
    }
    $("message").textContent = "Regression training complete. This model predicts continuous values.";
    await refreshExperimentHistory();
  } catch (error) { host.textContent = error.message; }
  finally { button.disabled = false; }
});


async function imageToGrayscalePixels(file, size = 28) {
  const bitmap = await createImageBitmap(file);
  const canvas = document.createElement("canvas");
  canvas.width = size; canvas.height = size;
  const context = canvas.getContext("2d", {willReadFrequently: true});
  context.drawImage(bitmap, 0, 0, size, size);
  bitmap.close?.();
  const rgba = context.getImageData(0, 0, size, size).data;
  const pixels = [];
  for (let i = 0; i < rgba.length; i += 4) {
    pixels.push((0.299 * rgba[i] + 0.587 * rgba[i + 1] + 0.114 * rgba[i + 2]) / 255);
  }
  return pixels;
}

function visionClassName(file) {
  const parts = (file.webkitRelativePath || "").split("/").filter(Boolean);
  if (parts.length >= 3) return parts[1];
  return file.name.includes("_") ? file.name.split("_")[0] : "";
}

async function collectVisionFolder(files, host) {
  if (files.length < 15 || files.length > 500) {
    throw new Error("Choose a folder containing 15 to 500 images, organized into class subfolders.");
  }
  const images = [], labels = [];
  for (let index = 0; index < files.length; index++) {
    const file = files[index];
    if (!file.type.startsWith("image/")) continue;
    const label = visionClassName(file);
    if (!label) throw new Error("Put each category's images in its own subfolder.");
    images.push(await imageToGrayscalePixels(file));
    labels.push(label);
    if (index % 10 === 0) host.textContent = "Preparing image " + (index + 1) + " of " + files.length + "…";
  }
  return {images, labels, image_size: 28};
}

$("vision-train").addEventListener("click", async () => {
  const button = $("vision-train"), host = $("vision-results");
  const files = Array.from($("vision-files").files || []);
  button.disabled = true;
  host.textContent = "Preparing image dataset…";
  try {
    if (files.length) activeVisionDataset = await collectVisionFolder(files, host);
    if (!activeVisionDataset) throw new Error("Choose an image folder or load a saved image dataset first.");
    const {images, labels, image_size} = activeVisionDataset;
    const response = await fetch("/api/train-image", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({images, labels, image_size,
        epochs: Number($("vision-epochs").value),
        batch_size: Number($("vision-batch").value),
        learning_rate: Number($("vision-rate").value)})
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Image training failed");
    activeModel = result.model;
    $("save-model").disabled = false;
    $("predict").disabled = true;
    $("vision-predict").disabled = false;
    $("export").disabled = false;
    $("export").onclick = () => {
      const blob = new Blob([JSON.stringify(activeModel)], {type: "application/json"});
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url; link.download = "neuroforge-cnn-model.json"; link.click();
      URL.revokeObjectURL(url);
    };
    host.replaceChildren();
    const summary = document.createElement("p");
    summary.textContent = "Training complete · device: " + result.device +
      " · architecture: " + result.architecture;
    host.appendChild(summary);
    for (const name of ["train", "validation", "test"]) {
      const score = result.evaluation[name];
      const line = document.createElement("p");
      line.textContent = name.toUpperCase() + " accuracy: " +
        (score.accuracy * 100).toFixed(1) + "% · " + score.sample_count + " images";
      host.appendChild(line);
    }
    $("vision-predict-result").textContent = "CNN is ready. Choose an image to test it.";
    $("message").textContent = "Image classifier trained using " + result.device + ".";
    await refreshExperimentHistory();
  } catch (error) { host.textContent = error.message; }
  finally { button.disabled = false; }
});

$("vision-predict").addEventListener("click", async () => {
  const file = $("vision-predict-file").files?.[0];
  if (!file || activeModel?.format !== "neuroforge-cnn") return;
  const host = $("vision-predict-result");
  host.textContent = "Classifying image…";
  try {
    const pixels = await imageToGrayscalePixels(file, activeModel.image_size);
    const response = await fetch("/api/predict-image", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({model: activeModel, pixels})
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Image prediction failed");
    host.textContent = "Predicted: " + result.predicted_class + " · " +
      Object.entries(result.probabilities).map(([name, value]) =>
        name + " " + (value * 100).toFixed(1) + "%").join(" · ") +
      " · device: " + result.device;
  } catch (error) { host.textContent = error.message; }
});


$("regression-save-dataset").addEventListener("click", async () => {
  try {
    const data = parseRegressionCSV();
    const name = $("library-name").value.trim() || "Regression dataset";
    await saveLibraryItem("datasets", {name, inputs: data.custom_inputs,
      targets: data.custom_targets, task: "regression"});
    $("message").textContent = "Regression dataset saved locally.";
  } catch (error) { $("message").textContent = error.message; }
});

$("multi-save-dataset").addEventListener("click", async () => {
  try {
    if ($("multi-dataset").value !== "custom") throw new Error("Choose Custom multi-class CSV first.");
    const data = parseMultiCSV();
    const name = $("library-name").value.trim() || "Multi-class dataset";
    await saveLibraryItem("datasets", {name, inputs: data.custom_inputs,
      targets: data.custom_labels, task: "multiclass"});
    $("message").textContent = "Multi-class dataset saved locally.";
  } catch (error) { $("message").textContent = error.message; }
});


$("vision-save-dataset").addEventListener("click", async () => {
  const host = $("vision-results");
  try {
    const files = Array.from($("vision-files").files || []);
    if (files.length) activeVisionDataset = await collectVisionFolder(files, host);
    if (!activeVisionDataset) throw new Error("Choose an image folder first.");
    const name = $("library-name").value.trim() || "Image dataset";
    await saveLibraryItem("datasets", {name, task: "image_classification",
      inputs: activeVisionDataset.images, targets: activeVisionDataset.labels,
      image_size: activeVisionDataset.image_size});
    $("message").textContent = "Image dataset saved locally and can be reused later.";
  } catch (error) { host.textContent = error.message; }
});


$("regression-sample").addEventListener("click", () => {
  const rows = ["x1,x2,target"];
  for (let index = 0; index < 40; index++) {
    const x1 = (index % 8) / 7;
    const x2 = Math.floor(index / 8) / 4;
    const target = 2 * x1 - 1.5 * x2 + 0.4;
    rows.push([x1.toFixed(4), x2.toFixed(4), target.toFixed(4)].join(","));
  }
  $("regression-csv").value = rows.join("\n");
});
