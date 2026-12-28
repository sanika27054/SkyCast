(() => {
  "use strict";

  const form = document.getElementById("trend-filters");
  if (!form) return;

  const status = document.getElementById("trend-status");
  const errorPanel = document.getElementById("trend-error");
  const retry = document.getElementById("trend-retry");
  const results = document.getElementById("trend-results");
  const empty = document.getElementById("trend-empty");
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const charts = {};

  const formatCount = (value) => Number(value).toLocaleString("en-US");
  const weekdayNames = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];
  const monthNames = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];

  const chartConfig = (label, items, key, title, type) => ({
    type,
    data: {
      labels: items.map((item) => {
        if (key === "hour") return `${String(item.hour).padStart(2, "0")}:00`;
        if (key === "weekday") return weekdayNames[item.weekday];
        return monthNames[item.month - 1] || String(item.month);
      }),
      datasets: [{
        label,
        data: items.map((item) => item.delay_rate === null ? null : item.delay_rate * 100),
        backgroundColor: type === "bar" ? "rgba(228, 163, 68, 0.62)" : "rgba(228, 163, 68, 0.1)",
        borderColor: "#e4a344",
        pointBackgroundColor: "#e4a344",
        pointBorderColor: "#11110f",
        pointRadius: 3,
        borderWidth: 2,
        fill: type === "line",
        tension: .18
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: reducedMotion.matches ? false : { duration: 300 },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: (context) => {
              const item = items[context.dataIndex];
              return `${context.parsed.y.toFixed(1)}% / ${formatCount(item.delayed)} of ${formatCount(item.flights)} flights`;
            }
          }
        }
      },
      scales: {
        x: { title: { display: true, text: title, color: "#a4a197" }, grid: { color: "#393832" }, ticks: { color: "#a4a197", maxRotation: 0, autoSkip: true } },
        y: { beginAtZero: true, max: 100, ticks: { color: "#a4a197", callback: (value) => `${value}%` }, grid: { color: "#393832" } }
      }
    }
  });

  const drawChart = (id, label, items, key, title, type, stateId) => {
    const state = document.getElementById(stateId);
    const populated = items.some((item) => item.flights > 0);
    if (!populated) {
      state.textContent = "No eligible records for this filter.";
      return;
    }
    if (!window.Chart) {
      state.textContent = "Chart library unavailable.";
      return;
    }
    state.hidden = true;
    charts[id]?.destroy();
    charts[id] = new window.Chart(document.getElementById(id), chartConfig(label, items, key, title, type));
  };

  const showError = (message) => {
    status.hidden = true;
    errorPanel.hidden = false;
    document.getElementById("trend-error-message").textContent = message;
  };

  async function loadTrends() {
    status.hidden = false;
    status.textContent = "Loading historical summaries...";
    errorPanel.hidden = true;
    results.hidden = true;
    empty.hidden = true;
    const query = new URLSearchParams();
    const airport = form.elements.airport.value;
    const airline = form.elements.airline.value;
    if (airport) query.set("airport", airport);
    if (airline) query.set("airline", airline);

    try {
      const response = await fetch(`/api/summary/trends?${query}`);
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Trend summary could not be loaded.");
      const totalFlights = data.months.reduce((sum, item) => sum + item.flights, 0);
      document.getElementById("trend-period").textContent =
        `${data.period || "PERIOD UNAVAILABLE"} / ${formatCount(totalFlights)} ELIGIBLE FLIGHTS`;
      status.hidden = true;
      if (!totalFlights) {
        empty.hidden = false;
        return;
      }
      results.hidden = false;
      drawChart("hour-chart", "Departure delay rate", data.hours, "hour", "Local scheduled hour", "bar", "hour-chart-state");
      drawChart("weekday-chart", "Departure delay rate", data.weekdays, "weekday", "Scheduled weekday", "bar", "weekday-chart-state");
      drawChart("month-chart", "Departure delay rate", data.months, "month", "Scheduled month", "line", "month-chart-state");
    } catch (error) {
      showError(error.message || "Trend summary could not be loaded.");
    }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    loadTrends();
  });
  retry.addEventListener("click", loadTrends);
  loadTrends();
})();
