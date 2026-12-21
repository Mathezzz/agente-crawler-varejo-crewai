from crewai import Agent, Task


def create_tasks(brand_name: str, agent: Agent) -> list[Task]:
    """
    Creates 4 sequential tasks for the store location pipeline.
    Each task receives the previous task's output via context=[].
    """

    # ── Task 1: Find the official website ─────────────────────────────────────
    task_find_website = Task(
        description=(
            f"Search DuckDuckGo for the official website of the Brazilian retail "
            f"brand '{brand_name}'. Use the query: '{brand_name} site oficial brasil'. "
            f"From the results, identify the most likely official domain. "
            f"Return ONLY the base URL (e.g., https://www.paguemenos.com.br). "
            f"Do not include any explanation — just the URL."
        ),
        expected_output=(
            "A single URL string, the official website of the brand. "
            "Example: https://www.paguemenos.com.br"
        ),
        agent=agent,
    )

    # ── Task 2: Find the Nossas Lojas page URL ────────────────────────────────
    task_find_stores_page = Task(
        description=(
            f"Using the official website URL from the previous task, "
            f"find the specific page that lists the brand's physical store locations. "
            f"First, search DuckDuckGo with: '{brand_name} nossas lojas endereços'. "
            f"Also try common URL patterns by appending these paths to the official domain: "
            f"/nossas-lojas, /lojas, /encontre-uma-loja, /onde-estamos, /stores. "
            f"Return ONLY the full URL of the store locations page. "
            f"Do not include any explanation — just the URL."
        ),
        expected_output=(
            "A single full URL pointing to the brand's store locations page. "
            "Example: https://www.paguemenos.com.br/nossas-lojas"
        ),
        agent=agent,
        context=[task_find_website],
    )

    # ── Task 3: Scrape and extract store data ─────────────────────────────────
    task_scrape_stores = Task(
        description=(
            "Use the local_spider_scraper tool to scrape the store locations page URL "
            "from the previous task. Then analyze the page content carefully and "
            "extract ALL store entries you can find.\n\n"
            "For each store, extract these fields:\n"
            "  - store_name: Name or identifier of the store location\n"
            "  - address: Full address (street, number, neighborhood, city, state, zip)\n"
            "  - city: City name extracted from the address\n"
            "  - state: Brazilian state abbreviation (UF), e.g. SP, RJ, CE\n"
            "  - latitude: Numeric latitude if found (optional)\n"
            "  - longitude: Numeric longitude if found (optional)\n"
            "  - phone: Phone number if available (optional)\n\n"
            "WHERE TO FIND COORDINATES — look in:\n"
            "  1. Google Maps links: ?ll=-3.71,-38.54 or /@-3.71,-38.54,17z\n"
            "  2. JSON-LD blocks: <script type='application/ld+json'>{\"geo\":{\"latitude\":...}}</script>\n"
            "  3. HTML data attributes: data-lat='-3.71' data-lng='-38.54'\n"
            "  4. Inline JavaScript: var stores = [{lat: -3.71, lng: -38.54}]\n\n"
            "Return the data as a valid JSON array. If no stores are found, "
            "return an empty array []."
        ),
        expected_output=(
            "A valid JSON array of store objects. Each object must have at minimum "
            "'store_name' and 'address'. Coordinates are optional.\n"
            "Example:\n"
            '[{"store_name": "Pague Menos - Fortaleza Centro", '
            '"address": "Rua Major Facundo, 500, Centro, Fortaleza, CE, 60025-100", '
            '"city": "Fortaleza", "state": "CE", '
            '"latitude": -3.7172, "longitude": -38.5433, "phone": "(85) 3311-0000"}]'
        ),
        agent=agent,
        context=[task_find_stores_page],
    )

    # ── Task 4: Format output for export ──────────────────────────────────────
    task_format_output = Task(
        description=(
            f"Take the JSON array of store data from the previous task and produce "
            f"a final structured summary for export. "
            f"Return the output in EXACTLY this format — do not add extra text:\n\n"
            f"BRAND: {brand_name}\n"
            f"STORE_COUNT: <number of stores>\n"
            f"DATA: <the complete JSON array>"
        ),
        expected_output=(
            f"Output in exactly this format:\n"
            f"BRAND: {brand_name}\n"
            f"STORE_COUNT: <integer>\n"
            f"DATA: <valid JSON array of store objects>"
        ),
        agent=agent,
        context=[task_scrape_stores],
    )

    return [
        task_find_website,
        task_find_stores_page,
        task_scrape_stores,
        task_format_output,
    ]
