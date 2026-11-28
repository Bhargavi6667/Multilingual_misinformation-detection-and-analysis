
// ---------- Mobile Navigation ----------

const menuToggle = document.getElementById("menuToggle");
const navLinks = document.getElementById("navLinks");

menuToggle.addEventListener("click", function () {
    navLinks.classList.toggle("show");

    const isOpen = navLinks.classList.contains("show");
    menuToggle.setAttribute("aria-expanded", isOpen);
});

document.querySelectorAll(".nav-links a").forEach(function (link) {
    link.addEventListener("click", function () {
        navLinks.classList.remove("show");
        menuToggle.setAttribute("aria-expanded", "false");
    });
});


// ---------- Footer Year ----------

document.getElementById("year").textContent =
    new Date().getFullYear();


// ---------- Character Counter ----------

const claimText = document.getElementById("claimText");
const charCount = document.getElementById("charCount");

claimText.addEventListener("input", function () {
    const count = claimText.value.length;

    charCount.textContent =
        count + (count === 1 ? " character" : " characters");
});


// ---------- Analysis Form ----------

const analyzeForm = document.getElementById("analyzeForm");
const formMessage = document.getElementById("formMessage");
const analysisResults = document.getElementById("analysisResults");
const analyzeButton = document.getElementById("analyzeButton");

analyzeForm.addEventListener("submit", async function (event) {

    event.preventDefault();

    const text = claimText.value.trim();

    analysisResults.hidden = true;
    analysisResults.replaceChildren();

    if (text.length === 0) {
        formMessage.textContent =
            "Please enter some text before submitting.";
        return;
    }

    if (text.length < 10) {
        formMessage.textContent =
            "Please enter at least 10 characters.";
        return;
    }

    formMessage.textContent = "Analyzing your text. Please wait...";
    analyzeButton.disabled = true;
    analyzeButton.textContent = "Analyzing...";

    try {

        const response = await fetch("/analyze", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                text: text
            })
        });

        const result = await response.json();

        if (!response.ok || !result.success) {
            formMessage.textContent =
                result.message || "Unable to analyze the text.";

            return;
        }

        formMessage.textContent = "Analysis completed successfully!";
        displayAnalysisResult(result);

    } catch (error) {

        console.error("Analysis error:", error);

        formMessage.textContent =
            "Unable to connect to the analysis server. Please try again.";

    } finally {

        analyzeButton.disabled = false;
        analyzeButton.textContent = "Analyze Claim →";

    }
});


// ---------- Helper: Create Safe Text Element ----------

function createTextElement(tag, className, content) {

    const element = document.createElement(tag);

    element.className = className;
    element.textContent = content ?? "";

    return element;
}


// ---------- Display Analysis Results ----------

function displayAnalysisResult(result) {

    analysisResults.replaceChildren();

    // Result heading
    const heading = createTextElement(
        "h3",
        "results-heading",
        "Analysis Results"
    );

    analysisResults.appendChild(heading);

    // Prediction card
    const predictionCard = document.createElement("div");
    predictionCard.className = "prediction-card";

    const prediction = result.prediction || "Unknown";

    const predictionClass =
        prediction === "Misinformation"
            ? "misinformation"
            : "credible";

    predictionCard.classList.add(predictionClass);

    predictionCard.appendChild(
        createTextElement("span", "result-label", "MODEL PREDICTION")
    );

    predictionCard.appendChild(
        createTextElement("h2", "prediction-value", prediction)
    );

    predictionCard.appendChild(
        createTextElement(
            "p",
            "result-language",
            "Detected Language: " +
            (result.language?.language_name || "Unknown")
        )
    );

    analysisResults.appendChild(predictionCard);

    // Model score cards
    const scoreGrid = document.createElement("div");
    scoreGrid.className = "score-grid";

    const scores = [
        {
            label: "Credible Score",
            value: result.credible_probability
        },
        {
            label: "Misinformation Score",
            value: result.misinformation_probability
        }
    ];

    scores.forEach(function (score) {

        const card = document.createElement("div");
        card.className = "score-card";

        card.appendChild(
            createTextElement("p", "score-label", score.label)
        );

        card.appendChild(
            createTextElement(
                "h3",
                "score-value",
                Number(score.value).toFixed(2) + "%"
            )
        );

        scoreGrid.appendChild(card);
    });

    analysisResults.appendChild(scoreGrid);

    // Model score explanation
    analysisResults.appendChild(
        createTextElement(
            "p",
            "score-note",
            "These percentages are model prediction scores, not verified probabilities of factual truth."
        )
    );

    // Evidence section
    const evidenceHeading = createTextElement(
        "h3",
        "evidence-heading",
        "Related Evidence"
    );

    analysisResults.appendChild(evidenceHeading);

    if (result.evidence && result.evidence.length > 0) {

        const evidenceList = document.createElement("div");
        evidenceList.className = "evidence-list";

        result.evidence.forEach(function (item, index) {

            const evidenceCard = document.createElement("article");
            evidenceCard.className = "evidence-card";

            evidenceCard.appendChild(
                createTextElement(
                    "h4",
                    "evidence-number",
                    "Evidence " + (index + 1)
                )
            );

            evidenceCard.appendChild(
                createTextElement(
                    "p",
                    "evidence-text",
                    item.evidence_text
                )
            );

            const source = document.createElement("p");
            source.className = "evidence-source";

            source.appendChild(
                createTextElement("strong", "", "Source: ")
            );

            const sourceURL = String(item.source || "");

            if (/^https?:\/\//i.test(sourceURL)) {

                const link = document.createElement("a");
                link.href = sourceURL;
                link.textContent = sourceURL;
                link.target = "_blank";
                link.rel = "noopener noreferrer";

                source.appendChild(link);

            } else {

                source.appendChild(
                    document.createTextNode(
                        sourceURL || "Source unavailable"
                    )
                );
            }

            evidenceCard.appendChild(source);

            evidenceCard.appendChild(
                createTextElement(
                    "p",
                    "evidence-similarity",
                    "Text Similarity: " +
                    Number(item.similarity_score).toFixed(2) + "%"
                )
            );

            evidenceList.appendChild(evidenceCard);
        });

        analysisResults.appendChild(evidenceList);

    } else {

        analysisResults.appendChild(
            createTextElement(
                "p",
                "no-evidence",
                "No related evidence was found for this claim."
            )
        );
    }

    // Disclaimer
    const disclaimer = createTextElement(
        "p",
        "analysis-disclaimer",
        "Disclaimer: TruthLens provides machine learning predictions and text-based evidence retrieval. Retrieved evidence may not directly verify the submitted claim. Always consult reliable sources and independent fact-checks."
    );

    analysisResults.appendChild(disclaimer);

    // Show results
    analysisResults.hidden = false;

    analysisResults.scrollIntoView({
        behavior: "smooth",
        block: "start"
    });
}
