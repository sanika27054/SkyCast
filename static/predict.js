(() => {
  "use strict";

  const form = document.getElementById("predict-form");
  if (!form) return;

  const origin = document.getElementById("origin");
  const destination = document.getElementById("destination");
  const airline = document.getElementById("airline");
  const time = document.getElementById("time");
  const error = document.getElementById("form-error");
  const submit = document.getElementById("predict-btn");
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  let predictionRequestId = 0;
  let historicalRequestId = 0;
  let predictionController = null;

  const escapeHtml = (value) => String(value == null ? "" : value).replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[char]));

  const setFlapValue = (value) => {
    const board = document.getElementById("probability-flap");
    const text = `${Number(value).toFixed(1)}%`;
    board.setAttribute("aria-label", text);
    board.innerHTML = Array.from(text).map((character, index) =>
      `<span class="flap-character${reducedMotion.matches ? "" : " flip"}" style="animation-delay:${index * 55}ms">${character}</span>`
    ).join("");
  };

  const saveSearch = async (flight, result) => {
    const status = document.getElementById("search-save-status");
    try {
      if (document.body.dataset.userSignedIn === "true") {
        const response = await fetch("/api/save-search", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            ...flight,
            probability: result.probability,
            risk: result.risk
          })
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Search could not be saved.");
        status.textContent = "Saved to your account.";
        return;
      }

      const key = "skycast.guestHistory";
      const saved = JSON.parse(localStorage.getItem(key) || "[]");
      if (!Array.isArray(saved)) throw new Error("Guest search history has an invalid format.");
      saved.unshift({
        origin: flight.origin,
        destination: flight.destination,
        airline: flight.airline,
        date: flight.date,
        time: flight.time,
        probability: result.probability,
        risk: result.risk,
        searched_at: new Date().toISOString()
      });
      localStorage.setItem(key, JSON.stringify(saved.slice(0, 20)));
      status.textContent = "Saved in this browser. Log in to sync searches.";
    } catch (error) {
      status.textContent = error.message || "Search history could not be saved.";
    }
  };

  const payload = () => ({
    origin: origin.value,
    destination: destination.value,
    airline: airline.value,
    date: form.elements.date.value,
    time: time.value
  });

  const loadHistoricalRate = async () => {
    const requestId = ++historicalRequestId;
    const rate = document.getElementById("historical-rate");
    const count = document.getElementById("historical-count");
    const period = document.getElementById("historical-period");
    rate.innerHTML = '<span class="historical-caption">Loading matching history...</span>';
    count.textContent = "";
    const selected = payload();
    const hour = selected.time ? selected.time.split(":")[0] : "";
    const query = new URLSearchParams({
      origin: selected.origin,
      destination: selected.destination,
      airline: selected.airline,
      hour
    });
    try {
      const response = await fetch(`/api/historical-rate?${query}`);
      if (requestId !== historicalRequestId) return;
      const data = await response.json();
      if (requestId !== historicalRequestId) return;
      if (!response.ok) throw new Error(data.error || "Historical rate unavailable.");
      period.textContent = data.period || "PERIOD UNAVAILABLE";
      if (!data.flights) {
        rate.innerHTML = '<span class="historical-caption">No matching historical flights in the supplied records.</span>';
        return;
      }
      rate.innerHTML = `<span class="historical-value">${(data.delay_rate * 100).toFixed(1)}%</span><span class="historical-caption">observed delay rate</span>`;
      count.textContent = `${data.delayed.toLocaleString()} delayed among ${data.flights.toLocaleString()} matching flights.`;
    } catch (requestError) {
      if (requestId !== historicalRequestId) return;
      rate.innerHTML = `<span class="historical-caption">${escapeHtml(requestError.message)}</span>`;
    }
  };

  const invalidatePrediction = () => {
    predictionRequestId += 1;
    predictionController?.abort();
    predictionController = null;
    submit.disabled = false;
    submit.firstElementChild.textContent = "RUN PREDICTION";
    document.getElementById("prediction-result").hidden = true;
    document.getElementById("prediction-pending").hidden = false;
    document.getElementById("weather-context").hidden = true;
    document.getElementById("search-save-status").textContent = "";
    error.textContent = "";
  };

  const swap = document.getElementById("swap");
  swap.addEventListener("click", () => {
    const previousOrigin = origin.value;
    origin.value = destination.value;
    destination.value = previousOrigin;
    invalidatePrediction();
    historicalRequestId += 1;
    loadHistoricalRate();
  });

  form.addEventListener("input", () => {
    invalidatePrediction();
    historicalRequestId += 1;
  });
  form.addEventListener("change", () => {
    invalidatePrediction();
    historicalRequestId += 1;
    loadHistoricalRate();
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    error.textContent = "";
    if (origin.value === destination.value) {
      error.textContent = "Origin and destination must be different.";
      return;
    }

    invalidatePrediction();
    const requestId = ++predictionRequestId;
    const controller = new AbortController();
    predictionController = controller;
    const flight = payload();
    submit.disabled = true;
    submit.firstElementChild.textContent = "CALCULATING";
    try {
      const response = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(flight),
        signal: controller.signal
      });
      if (requestId !== predictionRequestId) return;
      const data = await response.json();
      if (requestId !== predictionRequestId) return;
      if (!response.ok) throw new Error(data.error || "Prediction could not be calculated.");
      renderPrediction(data, flight);
    } catch (requestError) {
      if (requestId !== predictionRequestId || requestError.name === "AbortError") return;
      error.textContent = requestError.message || "Could not reach the prediction service.";
    } finally {
      if (requestId === predictionRequestId) {
        predictionController = null;
        submit.disabled = false;
        submit.firstElementChild.textContent = "RUN PREDICTION";
      }
    }
  });

  function renderPrediction(data, flight) {
    document.getElementById("prediction-pending").hidden = true;
    document.getElementById("prediction-result").hidden = false;
    setFlapValue(data.probability);

    const riskLine = document.querySelector(".risk-line");
    const risk = String(data.risk || "").toLowerCase();
    riskLine.dataset.risk = risk;
    document.getElementById("risk-label").textContent = `${data.risk || "Unavailable"} risk`;
    document.getElementById("prediction-route").textContent =
      `${flight.origin} TO ${flight.destination} / ${flight.airline} / ${flight.date} ${flight.time} LOCAL`;
    document.getElementById("prediction-summary").textContent =
      `The deployed model estimates a ${Number(data.probability).toFixed(1)}% probability of a departure delay of at least 15 minutes. This is a historical estimate, not an airline status.`;
    saveSearch(flight, data);

    const weatherPanel = document.getElementById("weather-context");
    if (data.weather) {
      const tempF = Number(data.weather.temperature_c) * 9 / 5 + 32;
      document.getElementById("weather-context-body").textContent =
        `${data.weather.condition || "Condition unavailable"} / ${tempF.toFixed(1)} F / wind ${Number(data.weather.wind_speed_kmh / 1.60934).toFixed(1)} mph`;
    } else {
      document.getElementById("weather-context-body").textContent = "Current origin weather is unavailable.";
    }
    const traffic = data.flights
      ? `${Number(data.flights.aircraft_count).toLocaleString()} nearby aircraft / ${Number(data.flights.airborne_count).toLocaleString()} airborne`
      : "Nearby aircraft data is unavailable.";
    const congestion = data.congestion == null ? "" : ` / congestion context ${Number(data.congestion).toFixed(1)} of 10`;
    document.getElementById("traffic-context-body").textContent = traffic + congestion;
    weatherPanel.hidden = false;
  }

  loadHistoricalRate();
})();
