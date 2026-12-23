(() => {
  "use strict";
  const {frames, metadata} = window.TRAINING_DATA;
  const $ = id => document.getElementById(id);
  const fmt = (n, digits = 3) => n.toLocaleString("pt-BR", {maximumFractionDigits: digits, minimumFractionDigits: digits});
  let index = frames.length - 1, neuron = 0, selected = 0, metric = "loss", timer = null;
  const weightLimit = Math.max(...frames.flatMap(f => f.weights.flatMap(w => w.map(Math.abs))));
  const colors = {loss:"#ff927f", accuracy:"#63e1bc", gradient_norm:"#b6a0ff"};
  const svgNS = "http://www.w3.org/2000/svg";
  $("seek").max = frames.length - 1;
  $("testResult").textContent = "Teste final · " + fmt(metadata.test_accuracy * 100, 2) + "%";

  function chart() {
    const svg = $("chart");
    const left = 52, right = 540, top = 18, bottom = 218;
    const values = frames.map(f => f[metric]);
    const max = metric === "accuracy" ? 1 : Math.max(...values) * 1.12;
    const x = i => left + (right-left) * frames[i].step / frames[frames.length-1].step;
    const y = v => bottom - (bottom-top) * v / max;
    const point = i => x(i).toFixed(2) + "," + y(values[i]).toFixed(2);
    let html = "";
    for (let i=0; i<=4; i++) {
      const v = max * i/4, yy = y(v);
      const label = metric === "accuracy" ? fmt(v*100,0)+"%" : fmt(v,2);
      html += '<line x1="'+left+'" y1="'+yy+'" x2="'+right+'" y2="'+yy+'" stroke="#34404e" stroke-dasharray="3 5"/>';
      html += '<text x="'+(left-9)+'" y="'+(yy+4)+'" text-anchor="end" fill="#9caabd" font-size="11">'+label+'</text>';
    }
    for (let i=0; i<=3; i++) {
      const xx = left + (right-left)*i/3;
      const step = Math.round(frames[frames.length-1].step*i/3);
      html += '<text x="'+xx+'" y="241" text-anchor="middle" fill="#9caabd" font-size="11">'+step+'</text>';
    }
    const points = Array.from({length:index+1}, (_,i) => point(i));
    const color = colors[metric];
    if (index > 0) {
      html += '<defs><linearGradient id="area" x1="0" x2="0" y1="0" y2="1"><stop stop-color="'+color+'" stop-opacity=".23"/><stop offset="1" stop-color="'+color+'" stop-opacity=".015"/></linearGradient></defs>';
      html += '<path d="M'+left+','+bottom+' L'+points.join(" L")+' L'+x(index)+','+bottom+' Z" fill="url(#area)"/>';
      html += '<polyline points="'+points.join(" ")+'" fill="none" stroke="'+color+'" stroke-width="2.6" stroke-linejoin="round"/>';
    }
    html += '<line x1="'+x(index)+'" x2="'+x(index)+'" y1="'+top+'" y2="'+bottom+'" stroke="'+color+'" stroke-dasharray="4 4" opacity=".65"/>';
    for (let i=0;i<=index;i++) html += '<circle cx="'+x(i)+'" cy="'+y(values[i])+'" r="'+(i===index?5:2.5)+'" fill="'+color+'" stroke="#19212d" stroke-width="1.5"/>';
    svg.innerHTML = html;
    $("chartStep").textContent = "Etapa " + frames[index].step;
    $("chartLegend").textContent = metric === "gradient_norm" ? "Norma do último lote" : "Validação / etapas registradas";
  }

  function drawWeights() {
    const weights = frames[index].weights[neuron];
    const ctx = $("weights").getContext("2d");
    const image = ctx.createImageData(28,28);
    weights.forEach((w,i) => {
      const strength = Math.min(1, Math.abs(w)/weightLimit);
      const target = w < 0 ? [71,139,215] : [250,135,111];
      for (let c=0;c<3;c++) image.data[i*4+c] = Math.round([32,41,54][c]*(1-strength)+target[c]*strength);
      image.data[i*4+3] = 255;
    });
    const off = document.createElement("canvas");
    off.width=off.height=28;
    off.getContext("2d").putImageData(image,0,0);
    ctx.imageSmoothingEnabled=false;
    ctx.drawImage(off,0,0,280,280);
    $("neuronLabel").textContent = String(neuron+1).padStart(2,"0") + " / " + frames[index].weights.length;
    $("weightRange").textContent = "Escala fixa ±" + fmt(weightLimit) + " · camada 1";
  }

  function drawPixels(canvas, pixels) {
    const ctx = canvas.getContext("2d");
    const image = ctx.createImageData(28,28);
    pixels.forEach((v,i) => {
      image.data[i*4]=image.data[i*4+1]=image.data[i*4+2]=v;
      image.data[i*4+3]=255;
    });
    ctx.putImageData(image,0,0);
  }

  function samples() {
    const container = $("samples");
    container.replaceChildren();
    frames[index].samples.forEach((sample,i) => {
      const button = document.createElement("button");
      button.className = "sample" + (i===selected?" selected":"");
      button.setAttribute("aria-label", "Imagem "+(i+1)+", classe real "+sample.label);
      button.setAttribute("aria-pressed", String(i===selected));
      const canvas = document.createElement("canvas");
      canvas.width=canvas.height=28;
      drawPixels(canvas,sample.pixels);
      const label = document.createElement("span");
      label.textContent = "Real " + sample.label;
      button.append(canvas,label);
      button.addEventListener("click", () => {selected=i; samples();});
      container.append(button);
    });
    const s = frames[index].samples[selected];
    const winner = s.probabilities.indexOf(Math.max(...s.probabilities));
    $("predictionTitle").innerHTML = "Previsão <strong>"+winner+"</strong> · classe real "+s.label;
    $("probabilities").innerHTML = s.probabilities.map((p,i) =>
      '<div class="bar-row '+(i===winner?"winner":"")+'"><span>'+i+'</span><div class="bar-track"><div class="bar-fill" style="width:'+(100*p)+'%"></div></div><span>'+fmt(100*p,1)+'%</span></div>'
    ).join("");
  }

  function render() {
    const f = frames[index];
    $("seek").value=index;
    $("frameLabel").textContent = "Quadro "+(index+1)+" / "+frames.length+" · época "+fmt(f.epoch,2);
    $("loss").textContent=fmt(f.loss);
    $("accuracy").textContent=fmt(f.accuracy*100,1)+"%";
    $("gradient").textContent=fmt(f.gradient_norm);
    chart(); drawWeights(); samples();
  }
  function stop() {
    if (timer !== null) clearInterval(timer);
    timer=null;
    $("play").textContent="▶";
    $("play").setAttribute("aria-label","Reproduzir");
  }
  $("play").addEventListener("click", () => {
    if (timer !== null) {stop(); return;}
    if (index===frames.length-1) index=0;
    render();
    $("play").textContent="Ⅱ";
    $("play").setAttribute("aria-label","Pausar");
    timer=setInterval(() => {
      if (index < frames.length-1) {index++; render();}
      if (index===frames.length-1) stop();
    },650);
  });
  $("seek").addEventListener("input", e => {stop(); index=Number(e.target.value); render();});
  $("reset").addEventListener("click", () => {stop(); index=0; render();});
  $("prev").addEventListener("click", () => {neuron=(neuron+frames[index].weights.length-1)%frames[index].weights.length; drawWeights();});
  $("next").addEventListener("click", () => {neuron=(neuron+1)%frames[index].weights.length; drawWeights();});
  document.querySelectorAll("[data-metric]").forEach(button => button.addEventListener("click", () => {
    metric=button.dataset.metric;
    document.querySelectorAll("[data-metric]").forEach(b => b.classList.toggle("active",b===button));
    chart();
  }));
  render();
})();
