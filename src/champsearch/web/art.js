// Local line icons and a single, static landscape. No external fonts or image requests.
const shapes = {
  ask: "M20 11a8 8 0 1 1-16 0a8 8 0 1 1 16 0M18 17l4 4",
  books: "M4 4v16M8 4v16M12 6v14M16 4l5 15",
  clock: "M3 5v5h5M3 10a9 9 0 1 1 1 7M12 7v5l4 2",
  key: "M13 11a5 5 0 1 1 2 2L7 21H3v-4zM17 7h.3",
  plus: "M5 12h14M12 5v14",
  arrow: "M12 20V4M5 11l7-7 7 7",
  clip: "M20 11l-8 8a6 6 0 0 1-8-8l8-8a4 4 0 0 1 6 6l-8 8a2 2 0 0 1-3-3l8-8",
  lines: "M4 5h16M4 10h11M4 15h16M4 20h9",
  compare: "M3 5h7v14H3zM14 5h7v14h-7z",
  chart: "M4 20V12h3v8zM11 20V4h3v16zM18 20V8h3v12z",
};
for (const icon of document.querySelectorAll("[data-icon]")) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 72;
  const ctx = canvas.getContext("2d");
  ctx.scale(3, 3);
  ctx.lineCap = ctx.lineJoin = "round";
  ctx.lineWidth = 1.85;
  ctx.strokeStyle = getComputedStyle(icon).color;
  ctx.stroke(new Path2D(shapes[icon.dataset.icon]));
  icon.setAttribute("aria-hidden", "true");
  icon.append(canvas);
}

const scene = document.querySelector("#scene");
function landscape() {
  const width = scene.clientWidth,
    height = scene.clientHeight;
  if (!width || !height) return;
  const dpr = Math.min(2, devicePixelRatio, 2400 / width);
  scene.width = width * dpr;
  scene.height = height * dpr;
  const c = scene.getContext("2d");
  c.scale(dpr, dpr);
  let seed = 153;
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const sky = c.createLinearGradient(0, 0, 0, height);
  sky.addColorStop(0, "#faf9f3");
  sky.addColorStop(0.53, "#fae7cf");
  sky.addColorStop(1, "#eee2c8");
  c.fillStyle = sky;
  c.fillRect(0, 0, width, height);
  c.fillStyle = "#ef9869";
  c.beginPath();
  c.arc(width * 0.72, height * 0.39, height * 0.132, 0, 2 * Math.PI);
  c.fill();
  c.strokeStyle = "#557169";
  for (const [x, y, s] of [
    [0.184, 0.24, 6],
    [0.203, 0.21, 4],
    [0.242, 0.17, 6],
    [0.225, 0.255, 4],
    [0.27, 0.21, 3],
  ]) {
    c.beginPath();
    c.moveTo(x * width - s, y * height - 2);
    c.lineTo(x * width, y * height + 1);
    c.lineTo(x * width + s, y * height - 2);
    c.stroke();
  }
  // Irregular layered ridges with increasing contrast in the foreground.
  const layers = [
    ["#d7d7bc", [0.28, 0.39, 0.32, 0.51, 0.44, 0.53, 0.35, 0.48, 0.41, 0.28, 0.4], 0],
    ["#b6c9b4", [0.46, 0.33, 0.51, 0.41, 0.55, 0.63, 0.47, 0.6, 0.47, 0.4, 0.28], 0],
    ["#8eb3a5", [0.26, 0.48, 0.55, 0.67, 0.59, 0.72, 0.56, 0.53, 0.62, 0.47, 0.44], 0.028],
    ["#608e84", [0.42, 0.54, 0.66, 0.66, 0.78, 0.8, 0.73, 0.69, 0.53, 0.61, 0.37], 0.065],
    ["#396e64", [0.59, 0.68, 0.68, 0.83, 0.85, 0.93, 0.81, 0.77, 0.72, 0.58, 0.54], 0.14],
    ["#184e47", [0.62, 0.75, 0.85, 0.92, 0.94, 1.06, 0.93, 0.89, 0.79, 0.8, 0.67], 0.23],
    ["#0c3935", [0.76, 0.91, 0.95, 1.03, 1.17, 1.26, 1.1, 1, 0.97, 0.9, 0.82], 0.37],
  ];
  for (const [color, peaks, growth] of layers) {
    const profile = [];
    let drift = 0;
    c.fillStyle = color;
    c.beginPath();
    c.moveTo(0, height);
    for (let x = 0; x <= width; x++) {
      const t = (x / width) * 10,
        i = Math.min(9, Math.floor(t));
      drift = 0.935 * drift + (random() - 0.5) * 0.014;
      const y =
        height *
        (peaks[i] + (peaks[i + 1] - peaks[i]) * (t - i) + drift + 0.009 * Math.sin(x * 0.085));
      profile.push(y);
      c.lineTo(x, y);
    }
    c.lineTo(width, height);
    c.fill();
    if (!growth) continue;
    const size = growth * height;
    for (let x = 0; x < width; x += 0.8 + random() * size * 0.1) {
      const base = profile[Math.floor(x)] + size * 0.07;
      const h = size * (0.15 + 0.85 * random() ** 3) * (0.7 + Math.abs(x / width - 0.5));
      if (base - h > height) continue;
      c.beginPath();
      c.moveTo(x, base - h);
      for (const sign of [1, -1]) {
        for (let j = 1; j <= 14; j++) {
          const v = (sign === 1 ? j : 15 - j) / 14;
          const w = sign * h * (0.015 + v * (0.06 + 0.095 * random()));
          c.lineTo(x + w * 0.38, base - h * (1 - v + 0.09));
          c.lineTo(x + w, base - h * (1 - v));
        }
        c.lineTo(x, sign === 1 ? base : base - h);
      }
      c.fill();
    }
  }
  const pixels = c.getImageData(0, 0, scene.width, scene.height),
    data = pixels.data;
  for (let i = 0; i < data.length; i += 4) {
    const grain = (random() - 0.5) * Math.min(20, (i / data.length) * 50);
    for (let j = i; j < i + 3; j++) data[j] += grain;
  }
  c.putImageData(pixels, 0, 0);
}
let task;
landscape();
window.addEventListener("resize", () => {
  clearTimeout(task);
  task = setTimeout(landscape, 160);
});
