// ======================================================
// LIVER DISEASE CLASSIFICATION SYSTEM
// ======================================================

document.addEventListener("DOMContentLoaded", () => {

    const form = document.querySelector("form");

    if (!form) return;

    form.addEventListener("submit", () => {

        const button = document.querySelector("button");

        button.innerHTML = `
            <i class="fa-solid fa-spinner fa-spin"></i>
            Predicting...
        `;

        button.disabled = true;

    });

});