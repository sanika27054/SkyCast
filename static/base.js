(() => {
  "use strict";

  const frame = document.getElementById("app-frame");
  const toggle = document.getElementById("nav-toggle");
  const storageKey = "skycast.sidebar-collapsed";

  if (frame && toggle) {
    try {
      const collapsed = localStorage.getItem(storageKey) === "true";
      frame.classList.toggle("sidebar-collapsed", collapsed);
      toggle.setAttribute("aria-expanded", String(!collapsed));
      toggle.setAttribute("aria-label", collapsed ? "Expand navigation" : "Collapse navigation");
    } catch (error) {
      console.warn("Sidebar preference could not be loaded.", error);
    }

    toggle.addEventListener("click", () => {
      const collapsed = frame.classList.toggle("sidebar-collapsed");
      toggle.setAttribute("aria-expanded", String(!collapsed));
      toggle.setAttribute("aria-label", collapsed ? "Expand navigation" : "Collapse navigation");
      try {
        localStorage.setItem(storageKey, String(collapsed));
      } catch (error) {
        console.warn("Sidebar preference could not be saved.", error);
      }
    });
  }

  if ("serviceWorker" in navigator) {
    window.addEventListener("load", () => {
      navigator.serviceWorker.register("/sw.js").catch((error) => {
        console.warn("Service worker registration failed.", error);
      });
    });
  }

  const escapeHtml = (value) => String(value == null ? "" : value).replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[char]));
  const authDialog = document.getElementById("auth-dialog");
  const historyDialog = document.getElementById("history-dialog");
  const authForm = document.getElementById("auth-form");
  const signedIn = document.body.dataset.userSignedIn === "true";
  let authMode = "login";

  const openAuth = (mode) => {
    authMode = mode;
    const signingUp = mode === "signup";
    document.getElementById("sign-in-tab").classList.toggle("active", !signingUp);
    document.getElementById("sign-up-tab").classList.toggle("active", signingUp);
    document.getElementById("sign-in-tab").setAttribute("aria-selected", String(!signingUp));
    document.getElementById("sign-up-tab").setAttribute("aria-selected", String(signingUp));
    document.getElementById("auth-name-field").hidden = !signingUp;
    document.getElementById("auth-name").required = signingUp;
    document.getElementById("auth-heading").textContent = signingUp ? "Create your account" : "Welcome back";
    document.getElementById("auth-submit").textContent = signingUp ? "CREATE ACCOUNT" : "LOG IN";
    document.getElementById("auth-password").autocomplete = signingUp ? "new-password" : "current-password";
    document.getElementById("auth-error").textContent = "";
    authDialog.showModal();
  };

  document.getElementById("sign-in-open")?.addEventListener("click", () => openAuth("login"));
  document.getElementById("sign-in-tab")?.addEventListener("click", () => openAuth("login"));
  document.getElementById("sign-up-tab")?.addEventListener("click", () => openAuth("signup"));

  const authError = new URLSearchParams(window.location.search).get("auth_error");
  if (authError) {
    const messages = {
      google_unavailable: "Google login is not configured yet.",
      google_cancelled: "Google login was cancelled.",
      google_failed: "Google login could not be completed. Try again."
    };
    openAuth("login");
    document.getElementById("auth-error").textContent = messages[authError] || "Login could not be completed.";
    window.history.replaceState(null, "", window.location.pathname);
  }

  document.querySelectorAll("[data-dialog-close]").forEach((button) => {
    button.addEventListener("click", () => document.getElementById(button.dataset.dialogClose).close());
  });

  authForm?.addEventListener("submit", async (event) => {
    event.preventDefault();
    const submit = document.getElementById("auth-submit");
    const error = document.getElementById("auth-error");
    error.textContent = "";
    submit.disabled = true;
    try {
      const response = await fetch(authMode === "signup" ? "/auth/signup" : "/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: document.getElementById("auth-name").value,
          email: document.getElementById("auth-email").value,
          password: document.getElementById("auth-password").value
        })
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "Account request failed.");
      window.location.reload();
    } catch (requestError) {
      error.textContent = requestError.message || "Account request failed.";
    } finally {
      submit.disabled = false;
    }
  });

  document.getElementById("logout-button")?.addEventListener("click", async () => {
    try {
      const response = await fetch("/auth/logout", { method: "POST" });
      if (!response.ok) throw new Error("Sign out could not be completed.");
      window.location.reload();
    } catch (error) {
      window.alert(error.message);
    }
  });

  const renderHistory = (items) => {
    const list = document.getElementById("history-list");
    if (!items.length) {
      list.innerHTML = "";
      document.getElementById("history-state").textContent = "No saved flight searches yet.";
      return;
    }
    document.getElementById("history-state").textContent = signedIn
      ? "Synced to your account."
      : "Stored in this browser only.";
    list.innerHTML = items.map((item) => `
      <div class="history-row">
        <div><strong>${escapeHtml(item.origin)} TO ${escapeHtml(item.destination)}</strong>
          <small>${escapeHtml(item.airline)} / ${escapeHtml(item.flight_date || item.date)} / ${escapeHtml(item.flight_time || item.time)} local</small>
        </div>
        <span>${Number(item.probability).toFixed(1)}%<small>${escapeHtml(item.risk)} risk</small></span>
      </div>`).join("");
  };

  const openHistory = async () => {
    const state = document.getElementById("history-state");
    document.getElementById("history-list").innerHTML = "";
    state.textContent = "Loading saved searches...";
    historyDialog.showModal();
    try {
      if (!signedIn) {
        renderHistory(JSON.parse(localStorage.getItem("skycast.guestHistory") || "[]"));
        return;
      }
      const response = await fetch("/api/history");
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "Saved searches could not be loaded.");
      renderHistory(result.items);
    } catch (error) {
      state.textContent = error.message || "Saved searches could not be loaded.";
    }
  };
  document.getElementById("history-open")?.addEventListener("click", openHistory);
})();
