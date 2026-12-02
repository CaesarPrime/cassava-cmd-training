"""Disease classes and the advice shown to the user (Table 3.4 of Chapter Three)."""

CLASS_INFO = {
    "CMD": {
        "name": "Cassava Mosaic Disease (CMD)",
        "advice": "Signs of cassava mosaic disease detected. Uproot and destroy the affected plant, do not use its "
                  "stems for planting, check neighbouring plants, and inform your extension agent.",
    },
    "CBSD": {
        "name": "Cassava Brown Streak Disease (CBSD)",
        "advice": "Possible cassava brown streak disease. Do not use stems from this plant for planting and ask an "
                  "extension agent to confirm the diagnosis.",
    },
    "CGM": {
        "name": "Cassava Green Mottle (CGM)",
        "advice": "Possible cassava green mottle. This can resemble mosaic disease; ask an extension agent to "
                  "confirm before removing plants.",
    },
    "CBB": {
        "name": "Cassava Bacterial Blight (CBB)",
        "advice": "Possible cassava bacterial blight. Remove badly affected plant parts, avoid moving stems from this "
                  "field, and seek advice from an extension agent.",
    },
    "Healthy": {
        "name": "Healthy",
        "advice": "No disease symptoms detected on this leaf. Continue to monitor your plants, especially young "
                  "leaves, and use clean planting material.",
    },
}

LOW_CONFIDENCE_ADVICE = ("The system is not sure about this image. Please retake the photograph in daylight with the "
                         "leaf filling the frame, or consult an extension agent.")
