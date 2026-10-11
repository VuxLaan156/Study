const form = document.getElementById("prediction-form");
const result = document.getElementById("result");

form.addEventListener("submit", async (event) => {
    event.preventDefault();

    const formData = new FormData(form);
    const data = Object.fromEntries(formData.entries());

    // Convert numeric fields from strings to numbers
    for (const key of Object.keys(data)) {
        if (key !== "city") {
            data[key] = Number(data[key]);
        }
    }

    result.textContent = "Predicting...";

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(data)
        });

        const output = await response.json();

        if (!response.ok) {
            throw new Error(output.error || "Prediction failed");
        }

        result.textContent =
            "Estimated Price: $" +
            output.predicted_price.toLocaleString("en-US");
    } catch (error) {
        result.textContent = "Error: " + error.message;
    }
});