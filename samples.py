"""Fixed sample inputs the toolkit runs on. Kept deterministic and inline."""

# A short article for the extractive summarizer.
ARTICLE = (
    "The city transit authority released its annual report this week. "
    "Ridership on the light rail network grew by twelve percent over the "
    "previous year, the fastest increase in a decade. Officials credited the "
    "growth to a new fare policy and extended weekend service. The report also "
    "noted that on-time performance improved across every line. Maintenance "
    "costs rose slightly because of an aging fleet of trains. The authority "
    "plans to buy forty new rail cars over the next three years. Community "
    "groups praised the expansion but asked for more accessible stations. "
    "Funding for the new cars will come from a mix of local taxes and federal "
    "grants. The authority said it expects ridership to keep climbing as the "
    "network reaches more neighborhoods."
)

# Short product-review style documents for sentiment scoring.
REVIEWS = [
    ("A11", "This app is absolutely amazing and the interface is beautiful and fast."),
    ("A12", "The update is terrible, it crashes constantly and I hate the new layout."),
    ("A13", "A solid release overall, a few minor bugs but nothing too annoying."),
    ("A14", "I really love how reliable and smooth the sync feature has become."),
    ("A15", "Honestly disappointing, the search is slow and the results are wrong."),
    ("A16", "Not bad, but not great either, the pricing feels a little expensive."),
    ("A17", "Excellent support team and a wonderful, helpful onboarding experience."),
    ("A18", "The worst experience, a broken checkout and useless error messages."),
    ("A19", "Fast, clear, and reliable, I would recommend this to my whole team."),
    ("A20", "The design is ugly and confusing, a real waste of a good idea."),
]

# Documents the corpus-level keyword extractor ranks over.
CORPUS = [
    "Renewable energy investment reached record levels as solar and wind "
    "capacity expanded across emerging markets and grids modernized.",
    "The central bank held interest rates steady while signaling caution "
    "about inflation and the pace of consumer spending growth.",
    "Researchers described a new machine learning model that improves "
    "translation quality for low resource languages using shared embeddings.",
    "Local farmers adopted drip irrigation and soil sensors to cut water use "
    "during a prolonged drought across the agricultural valley.",
]
