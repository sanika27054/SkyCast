(() => {
  "use strict";

  const content = document.getElementById("overview-data");
  if (!content) return;

  const status = document.getElementById("overview-status");
  const errorPanel = document.getElementById("overview-error");
  const retry = document.getElementById("overview-retry");
  let trendChart;

  const formatCount = (value) => Number(value).toLocaleString("en-US");
  const formatRate = (value) => `${(Number(value) * 100).toFixed(1)}%`;
  let airlineNames = {};
  const safeName = (code) => airlineNames[code] || code;
  const escapeHtml = (value) => String(value == null ? "" : value).replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[char]));

  const showError = (message) => {
    status.hidden = true;
    errorPanel.hidden = false;
    errorPanel.querySelector("p").textContent = message;
  };

  const renderAirline = (item, label) => `
    <div class="airline-extreme">
      <span class="airline-extreme-label">${label}</span>
      <strong>${escapeHtml(safeName(item.airline))} / ${escapeHtml(item.airline)}</strong>
      <span>${formatRate(item.delay_rate)}</span>
      <small>${formatCount(item.delayed)} delayed / ${formatCount(item.flights)} eligible flights</small>
    </div>`;

  const renderMonthly = (months) => {
    document.getElementById("monthly-table").innerHTML = months.map((item) => `
      <div class="month-cell">
        <span>${escapeHtml(item.period)}</span>
        <strong>${formatRate(item.delay_rate)}</strong>
        <small>${formatCount(item.flights)} flights</small>
      </div>`).join("");
  };

  const renderChart = (months) => {
    const canvas = document.getElementById("monthly-trend");
    const chartState = document.getElementById("chart-state");
    if (!window.Chart) {
      chartState.textContent = "The chart library did not load. Monthly values are listed below.";
      return;
    }
    chartState.hidden = true;
    trendChart?.destroy();
    const chartMonths = [];
    months.forEach((item, index) => {
      if (index) {
        const [year, month] = months[index - 1].period.split("-").map(Number);
        const nextYear = month === 12 ? year + 1 : year;
        const nextMonth = month === 12 ? 1 : month + 1;
        if (item.period !== `${nextYear}-${String(nextMonth).padStart(2, "0")}`) {
          chartMonths.push({ period: "—", delay_rate: null, flights: 0, delayed: 0 });
        }
      }
      chartMonths.push(item);
    });
    trendChart = new window.Chart(canvas, {
      type: "line",
      data: {
        labels: chartMonths.map((item) => item.period),
        datasets: [{
          label: "Departure delay rate",
          data: chartMonths.map((item) => item.delay_rate === null ? null : item.delay_rate * 100),
          borderColor: "#e4a344",
          backgroundColor: "rgba(228, 163, 68, 0.1)",
          pointBackgroundColor: "#e4a344",
          pointBorderColor: "#11110f",
          pointRadius: chartMonths.map((item) => item.delay_rate === null ? 0 : 3),
          pointHoverRadius: 5,
          borderWidth: 2,
          fill: true,
          tension: 0.18
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (context) => {
                const month = chartMonths[context.dataIndex];
                if (!month.flights) return "No records for this period";
                return `${context.parsed.y.toFixed(1)}% / ${formatCount(month.delayed)} of ${formatCount(month.flights)} flights`;
              }
            }
          }
        },
        scales: {
          x: { grid: { color: "#393832" }, ticks: { color: "#a4a197", maxRotation: 0, autoSkip: true } },
          y: {
            beginAtZero: true,
            grid: { color: "#393832" },
            ticks: { color: "#a4a197", callback: (value) => `${value}%` }
          }
        }
      }
    });
  };

  async function loadSummary() {
    status.hidden = false;
    errorPanel.hidden = true;
    content.hidden = true;
    try {
      const response = await fetch("/api/summary/overview");
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Flight summary could not be loaded.");
      if (!data.flights || !data.months.length || !data.airlines.length) {
        throw new Error("No eligible flight records were found for the supplied data period.");
      }
      airlineNames = data.airline_names || {};

      document.getElementById("coverage-label").textContent =
        `BTS HISTORY / ${data.period} / ${formatCount(data.flights)} ELIGIBLE FLIGHTS`;
      document.getElementById("delay-rate").textContent = formatRate(data.delay_rate);
      document.getElementById("flight-count").textContent = formatCount(data.flights);
      document.getElementById("model-count").textContent = formatCount(data.model.training_rows);
      document.getElementById("model-sample-detail").textContent =
        `Model training sample / ${formatCount(data.model.sampled_per_month[0])} per month`;
      document.getElementById("trend-period").textContent = data.period;
      document.getElementById("airline-extremes").innerHTML =
        renderAirline(data.airlines[0], "LOWEST OBSERVED RATE") +
        renderAirline(data.airlines[data.airlines.length - 1], "HIGHEST OBSERVED RATE");
      document.getElementById("dataset-note").textContent =
        `Cancelled and invalid records are excluded. The schedule-only model was refit on ${formatCount(data.model.training_rows)} sampled flights across ${data.period}; selection used ${formatCount(data.model.validation_rows)} flights from the ${data.model.validation_period} validation window.`;
      renderMonthly(data.months);
      content.hidden = false;
      status.hidden = true;
      renderChart(data.months);
    } catch (error) {
      showError(error.message || "Flight summary could not be loaded.");
    }
  }

  retry.addEventListener("click", loadSummary);
  loadSummary();
})();
