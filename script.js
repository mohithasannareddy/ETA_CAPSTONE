document.addEventListener("DOMContentLoaded", () => {
  const dateTarget = document.querySelector("[data-today]");
  if (dateTarget) {
    dateTarget.textContent = new Intl.DateTimeFormat(undefined, {
      weekday: "short",
      month: "short",
      day: "numeric",
    }).format(new Date());
  }

  const sidebar = document.querySelector("#sidebar");
  const menuToggle = document.querySelector("[data-menu-toggle]");
  if (sidebar && menuToggle) {
    menuToggle.addEventListener("click", () => {
      const isOpen = sidebar.classList.toggle("open");
      menuToggle.setAttribute("aria-expanded", String(isOpen));
    });
    document.addEventListener("click", (event) => {
      if (window.innerWidth <= 760 && sidebar.classList.contains("open")
          && !sidebar.contains(event.target) && !menuToggle.contains(event.target)) {
        sidebar.classList.remove("open");
        menuToggle.setAttribute("aria-expanded", "false");
      }
    });
  }

  document.querySelectorAll("[data-dismiss]").forEach((button) => {
    button.addEventListener("click", () => button.closest(".flash")?.remove());
  });
  document.querySelectorAll("[data-confirm]").forEach((form) => {
    form.addEventListener("submit", (event) => {
      if (!window.confirm(form.dataset.confirm)) event.preventDefault();
    });
  });

  const input = document.querySelector("#image-file");
  const zone = document.querySelector("#upload-zone");
  const previewWrap = document.querySelector("#preview-wrap");
  const preview = document.querySelector("#image-preview");
  const fileName = document.querySelector("#file-name");
  const clearButton = document.querySelector("#clear-image");
  const form = document.querySelector("#upload-form");
  let previewUrl;
  const allowedTypes = ["image/jpeg", "image/png", "image/webp"];
  const maxBytes = 8 * 1024 * 1024;

  function showFile(file) {
    if (!file) return;
    if (!allowedTypes.includes(file.type) || file.size > maxBytes) {
      window.alert("Choose a JPG, PNG, or WEBP image no larger than 8 MB.");
      input.value = "";
      return;
    }
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = URL.createObjectURL(file);
    preview.src = previewUrl;
    previewWrap.hidden = false;
    fileName.textContent = file.name;
  }

  if (input) input.addEventListener("change", () => showFile(input.files[0]));
  if (zone) {
    zone.addEventListener("dragover", (event) => {
      event.preventDefault();
      zone.classList.add("drag-over");
    });
    zone.addEventListener("dragleave", () => zone.classList.remove("drag-over"));
    zone.addEventListener("drop", (event) => {
      event.preventDefault();
      zone.classList.remove("drag-over");
      const file = event.dataTransfer.files[0];
      if (file) {
        input.files = event.dataTransfer.files;
        showFile(file);
      }
    });
  }
  if (clearButton) {
    clearButton.addEventListener("click", () => {
      input.value = "";
      previewWrap.hidden = true;
      fileName.textContent = "No image selected";
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      previewUrl = undefined;
    });
  }
  if (form) {
    form.addEventListener("submit", (event) => {
      const file = input.files[0];
      if (!file || !allowedTypes.includes(file.type) || file.size > maxBytes) {
        event.preventDefault();
        window.alert("Select a valid JPG, PNG, or WEBP image no larger than 8 MB.");
      }
    });
  }
});
