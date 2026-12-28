(() => {
  "use strict";

  const airportView = document.getElementById("airport-view");
  if (!airportView) return;

  const airportTab = document.getElementById("airport-tab");
  const airlineTab = document.getElementById("airline-tab");
  const airportPanel = document.getElementById("airport-view");
  const airlinePanel = document.getElementById("airline-view");
  const airportSearch = document.getElementById("airport-search");
  const airportSummary = document.getElementById("airport-summary");
  const airportLoading = document.getElementById("airport-loading");
  const airportError = document.getElementById("airport-error");
  const names = new Map(Array.from(document.querySelectorAll("#airport-list option"), (option) => {
    const match = option.value.match(/\(([A-Z0-9]{3})\)$/);
    return match ? [match[1], option.value.replace(/\s*\([A-Z0-9]{3}\)$/, "")] : ["", ""];
  }).filter(([code]) => code));
  const pointsElement = document.getElementById("airport-points");
  const points = pointsElement ? JSON.parse(pointsElement.textContent) : [];
  let airportChart;
  let map;
  let routeLayer;
  let selectedData;
  let routesVisible = true;
  let mapBounds;
  const markerByCode = new Map();
  const pointByCode = new Map(points.map((point) => [point.code, point]));
  let airlineRecords = [];
  let airlineNames = {};

  const count = (value) => Number(value).toLocaleString("en-US");
  const rate = (value) => `${(Number(value) * 100).toFixed(1)}%`;
  const escapeHtml = (value) => String(value == null ? "" : value).replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[char]));
  const codeFromSearch = () => {
    const value = airportSearch.value.trim();
    const code = value.match(/\(([A-Z0-9]{3})\)$/) || value.match(/^([A-Z0-9]{3})$/i);
    if (code) return code[1].toUpperCase();
    const city = value.toLocaleLowerCase();
    const matches = Array.from(names.entries())
      .filter(([, name]) => name.toLocaleLowerCase() === city);
    return matches.length === 1 ? matches[0][0] : "";
  };

  const setTab = (name) => {
    const airportsSelected = name === "airports";
    airportTab.classList.toggle("active", airportsSelected);
    airportTab.setAttribute("aria-selected", String(airportsSelected));
    airlineTab.classList.toggle("active", !airportsSelected);
    airlineTab.setAttribute("aria-selected", String(!airportsSelected));
    airportPanel.hidden = !airportsSelected;
    airlinePanel.hidden = airportsSelected;
    if (airportsSelected && map) map.invalidateSize();
  };
  airportTab.addEventListener("click", () => setTab("airports"));
  airlineTab.addEventListener("click", () => setTab("airlines"));

  const drawAirportChart = (hourly) => {
    const state = document.getElementById("airport-chart-state");
    const canvas = document.getElementById("airport-hour-chart");
    if (!window.Chart) {
      state.textContent = "Chart library unavailable. Hourly rates cannot be drawn.";
      return;
    }
    state.hidden = true;
    airportChart?.destroy();
    airportChart = new window.Chart(canvas, {
      type: "bar",
      data: {
        labels: hourly.map((item) => String(item.hour).padStart(2, "0")),
        datasets: [{
          label: "Observed delay rate",
          data: hourly.map((item) => item.delay_rate === null ? null : item.delay_rate * 100),
          backgroundColor: "rgba(228, 163, 68, 0.65)",
          borderColor: "#e4a344",
          borderWidth: 1
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { title: { display: true, text: "Scheduled hour / local", color: "#a4a197" }, grid: { color: "#393832" }, ticks: { color: "#a4a197", maxRotation: 0, autoSkip: true } },
          y: { beginAtZero: true, max: 100, ticks: { color: "#a4a197", callback: (value) => `${value}%` }, grid: { color: "#393832" } }
        }
      }
    });
  };

  const drawRoutes = (data) => {
    if (!map || !routeLayer) return;
    routeLayer.clearLayers();
    if (!routesVisible) return;
    const origin = pointByCode.get(data.airport);
    if (!origin) {
      document.getElementById("map-state").textContent = "This airport is outside the lower-48 map.";
      return;
    }
    let visibleRoutes = 0;
    const routeBounds = [[origin.lat, origin.lon]];
    data.most_delayed_routes.forEach((route) => {
      const destination = pointByCode.get(route.destination);
      if (!destination) return;
      const line = window.L.polyline(
        [[origin.lat, origin.lon], [destination.lat, destination.lon]],
        {
          className: "route-line",
          color: "#e4a344",
          weight: 1.5,
          opacity: .76,
          dashArray: "7 8",
          lineCap: "round"
        }
      ).addTo(routeLayer);
      routeBounds.push([destination.lat, destination.lon]);
      line.bindPopup(
        `<strong>${escapeHtml(origin.code)} → ${escapeHtml(destination.code)}</strong><br>` +
        `${rate(route.delay_rate)} delay / ${count(route.flights)} eligible flights`
      );
      visibleRoutes += 1;
    });
    if (visibleRoutes > 1) map.fitBounds(routeBounds, { padding: [34, 34], maxZoom: 5 });
    document.getElementById("map-state").textContent = visibleRoutes
      ? `${visibleRoutes} highest-rate routes from ${data.airport} / historical`
      : `No route coordinates available for ${data.airport}.`;
  };

  const renderAirport = (data) => {
    airportLoading.hidden = true;
    airportError.hidden = true;
    airportSummary.hidden = false;
    selectedData = data;
    document.getElementById("airport-name").textContent = data.city || names.get(data.airport) || data.airport;
    document.getElementById("airport-code").textContent = data.airport;
    document.getElementById("airport-period").textContent = data.period || "PERIOD UNAVAILABLE";
    document.getElementById("airport-delay-rate").textContent = data.delay_rate === null ? "Unavailable" : rate(data.delay_rate);
    document.getElementById("airport-flight-count").textContent =
      `${count(data.delayed)} delayed / ${count(data.flights)} eligible departures`;
    drawAirportChart(data.hourly);
    const routes = document.getElementById("airport-routes");
    routes.innerHTML = data.most_delayed_routes.length
      ? data.most_delayed_routes.map((item) => `
        <div class="route-item">
          <strong>${escapeHtml(data.airport)} - ${escapeHtml(item.destination)}</strong>
          <span>${rate(item.delay_rate)}</span>
          <small>${count(item.delayed)} delayed / ${count(item.flights)} flights</small>
        </div>`).join("")
      : '<p class="data-state">No route records are available for this airport in the supplied files.</p>';
    markerByCode.forEach((marker, code) => marker.setStyle({
      radius: code === data.airport ? 7 : 3.5,
      color: code === data.airport ? "#f5d296" : "#b77a2d",
      weight: code === data.airport ? 2 : 1,
      fillColor: "#e4a344",
      fillOpacity: code === data.airport ? 1 : .68
    }));
    drawRoutes(data);
  };

  const loadAirport = async (code) => {
    if (!code || !names.has(code)) {
      airportError.hidden = false;
      airportError.textContent = "Choose an airport from the suggestions.";
      return;
    }
    airportSearch.value = `${names.get(code)} (${code})`;
    airportLoading.hidden = false;
    airportLoading.textContent = `Loading historical records for ${code}...`;
    airportError.hidden = true;
    airportSummary.hidden = true;
    try {
      const response = await fetch(`/api/summary/airport/${encodeURIComponent(code)}`);
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Airport summary could not be loaded.");
      renderAirport(data);
      const marker = markerByCode.get(code);
      if (marker && map) {
        marker.openTooltip();
        if (!routesVisible) map.panTo(marker.getLatLng());
      }
    } catch (error) {
      airportLoading.hidden = true;
      airportError.hidden = false;
      airportError.textContent = error.message || "Airport summary could not be loaded.";
    }
  };

  document.getElementById("airport-search-form").addEventListener("submit", (event) => {
    event.preventDefault();
    loadAirport(codeFromSearch());
  });

  const createMap = () => {
    const state = document.getElementById("map-state");
    if (!window.L) {
      state.textContent = "Map library unavailable. Use airport search to select a location.";
      document.querySelectorAll(".map-actions button").forEach((button) => {
        button.disabled = true;
      });
      return;
    }
    map = window.L.map("airport-map", { scrollWheelZoom: false, zoomControl: true }).setView([39, -98], 4);
    const attribution = 'Tiles &copy; <a href="https://www.esri.com/">Esri</a>, HERE, Garmin, ' +
      '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a> and the GIS user community';
    const tileLayer = window.L.tileLayer(
      "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
      {
        maxZoom: 18,
        attribution
      }
    ).addTo(map);
    const labelLayer = window.L.tileLayer(
      "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
      {
        maxZoom: 18,
        attribution: ""
      }
    ).addTo(map);
    tileLayer.on("tileerror", () => {
      state.textContent = "Map tiles unavailable. Search and airport records are still available.";
    });
    labelLayer.on("tileerror", () => {
      state.textContent = "Map labels unavailable. Search and airport records are still available.";
    });
    const bounds = [];
    routeLayer = window.L.layerGroup().addTo(map);
    points.forEach((point) => {
      const marker = window.L.circleMarker([point.lat, point.lon], {
        radius: 3.5,
        color: "#b77a2d",
        weight: 1,
        fillColor: "#e4a344",
        fillOpacity: .68,
        keyboard: true
      }).addTo(map);
      marker.bindTooltip(`${point.city} (${point.code})`, { direction: "top" });
      marker.on("click", () => loadAirport(point.code));
      markerByCode.set(point.code, marker);
      pointByCode.set(point.code, point);
      bounds.push([point.lat, point.lon]);
    });
    if (bounds.length) {
      mapBounds = window.L.latLngBounds(bounds);
      map.fitBounds(mapBounds, { padding: [18, 18], maxZoom: 5 });
    }
    state.textContent = "Select an airport to reveal its highest-rate historical routes.";
    document.getElementById("map-reset").addEventListener("click", () => {
      if (mapBounds) map.fitBounds(mapBounds, { padding: [18, 18], maxZoom: 5 });
      else map.setView([39, -98], 4);
    });
    document.getElementById("map-route-toggle").addEventListener("click", (event) => {
      routesVisible = !routesVisible;
      event.currentTarget.setAttribute("aria-pressed", String(routesVisible));
      event.currentTarget.textContent = routesVisible ? "ROUTES ON" : "ROUTES OFF";
      if (selectedData) drawRoutes(selectedData);
    });
    const mapShell = document.getElementById("map-shell");
    const fullscreenButton = document.getElementById("map-fullscreen");
    const fullscreenExitButton = document.getElementById("map-fullscreen-exit");
    fullscreenButton.addEventListener("click", async () => {
      try {
        if (document.fullscreenElement === mapShell) {
          await document.exitFullscreen();
        } else if (mapShell.requestFullscreen) {
          await mapShell.requestFullscreen();
        } else {
          state.textContent = "Full-screen view is unavailable in this browser.";
        }
      } catch (error) {
        state.textContent = "Full-screen view could not be opened.";
      }
    });
    fullscreenExitButton.addEventListener("click", async () => {
      try {
        await document.exitFullscreen();
      } catch (error) {
        state.textContent = "Full-screen view could not be closed.";
      }
    });
    document.addEventListener("fullscreenchange", () => {
      fullscreenButton.textContent = document.fullscreenElement === mapShell ? "COLLAPSE" : "EXPAND";
      map.invalidateSize();
    });
  };

  const renderRanking = (data) => {
    airlineRecords = data.airlines;
    airlineNames = data.airline_names || {};
    document.getElementById("airline-period").textContent =
      `BTS HISTORY / ${data.period} / ${airlineRecords.length} CARRIERS`;
    document.getElementById("airline-ranking-state").hidden = true;
    const table = document.getElementById("airline-ranking");
    table.innerHTML = airlineRecords.map((item, index) => `
      <div class="ranking-row">
        <span class="ranking-number">${String(index + 1).padStart(2, "0")}</span>
        <span class="ranking-name">${escapeHtml(airlineNames[item.airline] || item.airline)}<small>${escapeHtml(item.airline)} / ${count(item.flights)} eligible flights</small></span>
        <strong class="ranking-rate">${rate(item.delay_rate)}</strong>
        <button type="button" data-carrier="${escapeHtml(item.airline)}">COMPARE</button>
      </div>`).join("");
    table.hidden = false;
    table.querySelectorAll("[data-carrier]").forEach((button) => {
      button.addEventListener("click", () => {
        document.getElementById("airline-a").value = button.dataset.carrier;
        setTab("airlines");
        compareAirlines();
      });
    });
    compareAirlines();
  };

  const compareAirlines = () => {
    const firstCode = document.getElementById("airline-a").value;
    const secondCode = document.getElementById("airline-b").value;
    const result = document.getElementById("airline-comparison-result");
    if (firstCode === secondCode) {
      result.textContent = "Choose two different carriers to compare.";
      return;
    }
    const items = [firstCode, secondCode].map((code) => airlineRecords.find((item) => item.airline === code));
    if (items.some((item) => !item)) {
      result.textContent = "Carrier records are unavailable for this comparison.";
      return;
    }
    result.innerHTML = items.map((item) => `
      <div class="comparison-item">
        <strong>${escapeHtml(airlineNames[item.airline] || item.airline)} / ${escapeHtml(item.airline)}</strong>
        <span>${rate(item.delay_rate)}</span>
        <small>${count(item.delayed)} delayed / ${count(item.flights)} eligible flights</small>
      </div>`).join("");
  };

  document.getElementById("airline-comparison-form").addEventListener("submit", (event) => {
    event.preventDefault();
    compareAirlines();
  });

  const loadAirlines = async () => {
    const error = document.getElementById("airline-ranking-error");
    try {
      const response = await fetch("/api/summary/airlines");
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Carrier summary could not be loaded.");
      renderRanking(data);
    } catch (requestError) {
      document.getElementById("airline-ranking-state").hidden = true;
      error.hidden = false;
      error.textContent = requestError.message || "Carrier summary could not be loaded.";
    }
  };

  createMap();
  loadAirlines();
})();
