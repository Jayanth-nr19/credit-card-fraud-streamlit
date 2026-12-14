
import json
import base64
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components


# 1. Application configuration

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)


# 2. Dashboard styling

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
h1 {
    color: #2563eb;
}
</style>
""", unsafe_allow_html=True)


# 3. Application heading

st.title("💳 Credit Card Fraud Detection")

st.subheader("Machine Learning Research Dashboard")

st.caption(
    "University of Hertfordshire | "
    "MSc Data Science | Group 29"
)


# 4. Load the executed notebook

BASE_DIR = Path(__file__).resolve().parent

NOTEBOOK_PATH = BASE_DIR / "Credit_Card_Fraud_Detection_Using_Machine_Learning.ipynb"

if not NOTEBOOK_PATH.exists():
    st.error("Research notebook not found.")
    st.stop()


@st.cache_data
def load_notebook(path, modified_time):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


notebook = load_notebook(
    NOTEBOOK_PATH,
    NOTEBOOK_PATH.stat().st_mtime
)


def get_text(value):
    if isinstance(value, list):
        return "".join(value)

    return str(value)


# 5. Organise research sections

sections = {"Project Overview": []}

current_section = "Project Overview"

for cell in notebook["cells"]:

    source = get_text(cell.get("source", ""))

    if cell["cell_type"] == "markdown":

        lines = source.strip().splitlines()

        if lines and lines[0].startswith("## "):

            heading = lines[0][3:].strip()

            if heading.startswith("20."):
                break

            current_section = heading

            sections.setdefault(
                current_section,
                []
            )

    sections[current_section].append(cell)


# 6. Sidebar navigation

st.sidebar.title("Research Navigation")

selected_section = st.sidebar.radio(
    "Select research section",
    list(sections.keys())
)

st.sidebar.divider()

show_code = st.sidebar.checkbox(
    "Show Python source code",
    value=False
)

show_outputs = st.sidebar.checkbox(
    "Show execution results",
    value=True
)

st.sidebar.divider()

st.sidebar.info(
    "Credit Card Fraud Detection\n\n"
    "Interactive Machine Learning Research Dashboard"
)


# 7. Research summary

research_cells = [
    cell
    for cells in sections.values()
    for cell in cells
]

code_cells = [
    cell
    for cell in research_cells
    if cell["cell_type"] == "code"
]

plot_count = sum(
    any(
        key.startswith("image/")
        for key in output.get("data", {})
    )
    for cell in code_cells
    for output in cell.get("outputs", [])
)

output_count = sum(
    len(cell.get("outputs", []))
    for cell in code_cells
)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Research Sections", len(sections))
c2.metric("Code Cells", len(code_cells))
c3.metric("Saved Plots", plot_count)
c4.metric("Saved Outputs", output_count)

st.divider()


# 8. Display research content

for cell in sections[selected_section]:

    source = get_text(cell.get("source", ""))

    if cell["cell_type"] == "markdown":

        st.markdown(source)

    elif cell["cell_type"] == "code":

        if show_code:

            with st.expander("View Python Implementation"):

                st.code(
                    source,
                    language="python"
                )

        if not show_outputs:
            continue

        for output in cell.get("outputs", []):

            output_type = output.get("output_type")

            # Display printed results

            if output_type == "stream":

                st.text(
                    get_text(output.get("text", ""))
                )

            # Display plots and result tables

            elif output_type in [
                "display_data",
                "execute_result"
            ]:

                data = output.get("data", {})

                if "image/png" in data:

                    image = base64.b64decode(
                        get_text(data["image/png"])
                    )

                    st.image(
                        image,
                        use_container_width=True
                    )

                elif "image/jpeg" in data:

                    image = base64.b64decode(
                        get_text(data["image/jpeg"])
                    )

                    st.image(
                        image,
                        use_container_width=True
                    )

                elif "image/svg+xml" in data:

                    st.image(
                        get_text(data["image/svg+xml"])
                    )

                elif "text/html" in data:

                    components.html(
                        get_text(data["text/html"]),
                        height=450,
                        scrolling=True
                    )

                elif "text/markdown" in data:

                    st.markdown(
                        get_text(data["text/markdown"])
                    )

                elif "text/plain" in data:

                    st.text(
                        get_text(data["text/plain"])
                    )

                else:

                    st.caption(
                        "Unsupported notebook output format."
                    )

            # Display original execution errors

            elif output_type == "error":

                st.warning(
                    "An execution error was recorded "
                    "in the original notebook."
                )

                st.code(
                    get_text(output.get("evalue", ""))
                )


# 9. Dashboard footer

st.divider()

st.caption(
    "University of Hertfordshire | Group 29 | "
    "Credit Card Fraud Detection Using Machine Learning"
)

st.caption(
    "This dashboard presents saved academic research "
    "results and is not a production banking system."
)
