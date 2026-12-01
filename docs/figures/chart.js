// Interactive charts for the paper's figures: rows of panels, mean line + shaded band (± std. error) per method,
// shared legend per figure (hover a key to highlight that method, click to pin it), crosshair + tooltip per panel.
// No dependencies. Each .chart[data-fig="<id>"] draws window.PAPER_FIGS[<id>] (figures/data.js, built by
// scripts/build_data.py from the curves the paper's figure scripts draw).
(function () {
  "use strict";
  var NS = "http://www.w3.org/2000/svg";
  var W = 340, ML = 54, MR = 12, MB = 44, PH = 200, LINE = 17;
  var uid = 0;

  function el(name, attrs, parent) {
    var e = document.createElementNS(NS, name);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }

  function decimals(ts) {
    var d = 0;
    ts.forEach(function (t) { var s = String(t), i = s.indexOf("."); if (i >= 0) d = Math.max(d, s.length - i - 1); });
    return Math.min(d, 4);
  }

  function nearest(arr, x) {
    var lo = 0, hi = arr.length - 1;
    while (hi - lo > 1) { var mid = (lo + hi) >> 1; if (arr[mid] < x) lo = mid; else hi = mid; }
    return Math.abs(arr[lo] - x) <= Math.abs(arr[hi] - x) ? lo : hi;
  }

  // Path through the points, broken where a value is missing.
  function path(xs, ys) {
    var d = "", pen = false;
    for (var i = 0; i < xs.length; i++) {
      if (ys[i] == null || !isFinite(ys[i])) { pen = false; continue; }
      d += (pen ? "L" : "M") + xs[i].toFixed(1) + "," + ys[i].toFixed(1);
      pen = true;
    }
    return d;
  }

  function bandPath(xs, lo, hi) {
    var d = "", run = [];
    function flush() {
      if (run.length > 1) {
        d += "M" + run.map(function (i) { return xs[i].toFixed(1) + "," + hi[i].toFixed(1); }).join("L");
        d += "L" + run.slice().reverse().map(function (i) { return xs[i].toFixed(1) + "," + lo[i].toFixed(1); }).join("L") + "Z";
      }
      run = [];
    }
    for (var i = 0; i < xs.length; i++) {
      if (lo[i] == null || hi[i] == null) flush(); else run.push(i);
    }
    flush();
    return d;
  }

  function median(a) {
    var s = a.slice().sort(function (x, y) { return x - y; });
    return s.length ? s[s.length >> 1] : 0;
  }

  function render(root, fig) {
    var marks = [], pinned = null;

    function highlight(name) {
      marks.forEach(function (m) { m.el.style.opacity = name == null || m.name === name ? "" : 0.12; });
      keys.forEach(function (k) { k.el.classList.toggle("off", name != null && k.name !== name); });
    }

    var head = document.createElement("div");
    head.className = "chart-head";
    var keys = fig.legend.map(function (s) {
      var item = document.createElement("button");
      item.type = "button";
      item.className = "key";
      var sw = document.createElement("i");
      sw.style.background = s.ls === "--" ? "repeating-linear-gradient(90deg," + s.color + " 0 6px,transparent 6px 10px)" : s.color;
      item.appendChild(sw);
      item.appendChild(document.createTextNode(s.name));
      item.addEventListener("mouseenter", function () { highlight(s.name); });
      item.addEventListener("mouseleave", function () { highlight(pinned); });
      item.addEventListener("focus", function () { highlight(s.name); });
      item.addEventListener("blur", function () { highlight(pinned); });
      item.addEventListener("click", function () { pinned = pinned === s.name ? null : s.name; highlight(pinned); });
      head.appendChild(item);
      return { name: s.name, el: item };
    });
    root.appendChild(head);

    var tip = document.createElement("div");
    tip.className = "chart-tip";
    tip.hidden = true;

    fig.rows.forEach(function (row) {
      if (row.title) {
        var t = document.createElement("p");
        t.className = "chart-row-title";
        t.textContent = row.title;
        root.appendChild(t);
      }
      var grid = document.createElement("div");
      grid.className = "chart-panels";
      grid.style.setProperty("--cols", fig.cols || row.panels.length);
      root.appendChild(grid);
      var nt = Math.max.apply(null, row.panels.map(function (p) { return p.title.length; }));
      row.panels.forEach(function (p) { drawPanel(grid, p, nt); });
    });
    root.appendChild(tip);

    function drawPanel(grid, p, nt) {
      var MT = nt * LINE + 16, H = MT + PH + MB, PW = W - ML - MR;
      var x0 = p.xlim[0], x1 = p.xlim[1], y0 = p.ylim[0], y1 = p.ylim[1];
      var sx = function (v) { return ML + (v - x0) / (x1 - x0) * PW; };
      var sy = function (v) { return MT + (1 - (v - y0) / (y1 - y0)) * PH; };
      var invx = function (px) { return x0 + (px - ML) / PW * (x1 - x0); };

      var svg = el("svg", { viewBox: "0 0 " + W + " " + H, role: "img", tabindex: "0",
                            "aria-label": p.ylabel + ", " + p.title.join(" ") + ": " +
                              p.series.map(function (s) { return s.name; }).join(", ") });
      grid.appendChild(svg);
      var clip = "chart-clip-" + (uid++);
      el("rect", { x: ML - 6, y: MT - 6, width: PW + 12, height: PH + 12 }, el("clipPath", { id: clip }, el("defs", {}, svg)));

      p.title.forEach(function (t, i) {
        el("text", { x: ML + PW / 2, y: 16 + i * LINE, class: i ? "sub" : "title", "text-anchor": "middle" }, svg).textContent = t;
      });

      var yd = decimals(p.yticks), xd = decimals(p.xticks);
      p.yticks.forEach(function (v) {
        el("line", { x1: ML, x2: W - MR, y1: sy(v), y2: sy(v), class: "grid" }, svg);
        el("text", { x: ML - 6, y: sy(v) + 4, class: "tick", "text-anchor": "end" }, svg).textContent = v.toFixed(yd);
      });
      p.xticks.forEach(function (v) {
        el("line", { x1: sx(v), x2: sx(v), y1: MT + PH, y2: MT + PH + 4, class: "axis" }, svg);
        el("text", { x: sx(v), y: MT + PH + 17, class: "tick", "text-anchor": "middle" }, svg).textContent = v.toFixed(xd);
      });
      el("line", { x1: ML, x2: W - MR, y1: MT + PH, y2: MT + PH, class: "axis" }, svg);
      el("text", { x: ML + PW / 2, y: H - 6, class: "label", "text-anchor": "middle" }, svg).textContent = p.xlabel;
      el("text", { x: 0, y: 0, class: "label", "text-anchor": "middle",
                   transform: "translate(12 " + (MT + PH / 2) + ") rotate(-90)" }, svg).textContent = p.ylabel;

      var plot = el("g", { "clip-path": "url(#" + clip + ")" }, svg);
      p.series.forEach(function (s) {
        if (!s.se) return;
        var xs = s.x.map(sx);
        var up = s.y.map(function (m, i) { return m == null || s.se[i] == null ? null : sy(m + s.se[i]); });
        var dn = s.y.map(function (m, i) { return m == null || s.se[i] == null ? null : sy(m - s.se[i]); });
        marks.push({ name: s.name, el: el("path", { d: bandPath(xs, dn, up), fill: s.color, class: "band" }, plot) });
      });
      p.series.forEach(function (s) {
        var g = el("g", {}, plot);
        var line = el("path", { d: path(s.x.map(sx), s.y.map(function (v) { return v == null ? null : sy(v); })),
                                  stroke: s.color, class: "line" }, g);
        if (s.ls === "--") line.setAttribute("stroke-dasharray", "6 4");
        if (s.marker) s.x.forEach(function (x, i) {
          if (s.y[i] != null) el("circle", { cx: sx(x), cy: sy(s.y[i]), r: 2.6, fill: s.color }, g);
        });
        s.tol = Math.max(0.6 * median(s.x.slice(1).map(function (x, i) { return x - s.x[i]; })), (x1 - x0) / 120);
        marks.push({ name: s.name, el: g });
      });

      var hair = el("line", { y1: MT, y2: MT + PH, class: "hair", visibility: "hidden" }, svg);
      var dots = p.series.map(function (s) {
        return el("circle", { r: 4, fill: s.color, class: "dot", visibility: "hidden" }, svg);
      });
      var current = null;

      function show(step, clientX, clientY) {
        current = step;
        var x = sx(step);
        hair.setAttribute("x1", x); hair.setAttribute("x2", x); hair.setAttribute("visibility", "visible");
        var rows = [];
        p.series.forEach(function (s, j) {
          var i = nearest(s.x, step), d = dots[j];
          var on = Math.abs(s.x[i] - step) <= s.tol && s.y[i] != null;
          if (on) { d.setAttribute("cx", sx(s.x[i])); d.setAttribute("cy", sy(s.y[i])); rows.push({ s: s, i: i }); }
          d.setAttribute("visibility", on && s.y[i] >= y0 && s.y[i] <= y1 ? "visible" : "hidden");
        });
        rows.sort(function (a, b) { return b.s.y[b.i] - a.s.y[a.i]; });
        tip.textContent = "";
        var h = document.createElement("div");
        h.className = "tip-step";
        h.textContent = p.title[p.title.length - 1] + " · " + p.xlabel + " " + (+step.toFixed(xd ? xd + 1 : 0));
        tip.appendChild(h);
        rows.forEach(function (r) {
          var row = document.createElement("div");
          row.className = "tip-row";
          var k = document.createElement("i");
          k.style.background = r.s.color;
          var v = document.createElement("strong");
          var se = r.s.se && r.s.se[r.i] != null ? " ± " + r.s.se[r.i].toFixed(3) : "";
          v.textContent = r.s.y[r.i].toFixed(3) + se;
          var n = document.createElement("span");
          n.textContent = r.s.name;
          row.appendChild(k); row.appendChild(v); row.appendChild(n);
          tip.appendChild(row);
        });
        tip.hidden = false;
        var box = root.getBoundingClientRect(), r = svg.getBoundingClientRect(), scale = r.width / W;
        var px = clientX != null ? clientX : r.left + x * scale;
        var py = clientY != null ? clientY : r.top + MT * scale;
        var left = px - box.left + 14, top = py - box.top + 14;
        if (left + tip.offsetWidth > box.width) left = px - box.left - tip.offsetWidth - 14;
        tip.style.left = Math.max(0, left) + "px";
        tip.style.top = top + "px";
      }

      function hide() {
        current = null;
        tip.hidden = true;
        hair.setAttribute("visibility", "hidden");
        dots.forEach(function (d) { d.setAttribute("visibility", "hidden"); });
      }

      function move(e) {
        var r = svg.getBoundingClientRect();
        var vx = (e.clientX - r.left) / r.width * W;
        if (vx < ML - 10 || vx > W - MR + 10) return hide();
        show(Math.min(x1, Math.max(x0, invx(vx))), e.clientX, e.clientY);
      }
      svg.addEventListener("pointermove", move);
      svg.addEventListener("pointerdown", move);
      svg.addEventListener("pointerleave", hide);
      svg.addEventListener("focus", function () { show(current != null ? current : (x0 + x1) / 2); });
      svg.addEventListener("blur", hide);
      svg.addEventListener("keydown", function (e) {
        var stepBy = (x1 - x0) / 60, at = current != null ? current : (x0 + x1) / 2;
        if (e.key === "ArrowRight") at = Math.min(x1, at + stepBy);
        else if (e.key === "ArrowLeft") at = Math.max(x0, at - stepBy);
        else if (e.key === "Escape") return hide();
        else return;
        e.preventDefault();
        show(at);
      });
    }
  }

  if (window.PAPER_FIGS) {
    document.querySelectorAll(".chart[data-fig]").forEach(function (root) {
      var fig = window.PAPER_FIGS[root.getAttribute("data-fig")];
      if (!fig) return;
      root.textContent = "";
      render(root, fig);
    });
  }
})();
