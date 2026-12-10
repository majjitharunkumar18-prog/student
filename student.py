
                with st.spinner("AI Mentor is thinking..."):

                    if "GROQ_API_KEY" not in st.secrets:
                        raise RuntimeError(
                            "GROQ_API_KEY is missing. Add it in "
                            "Streamlit Cloud → App settings → Secrets."
                        )

                    client = Groq(
                        api_key=st.secrets["GROQ_API_KEY"]
                    )

                    response = client.chat.completions.create(
                        model="openai/gpt-oss-120b",
                        messages=messages,
                        temperature=0.7,
                        max_tokens=1500
                    )

                    answer = response.choices[0].message.content

                    st.markdown(answer)

            st.session_state.career_messages.append({
                "role": "assistant",
                "content": answer
            })

        except Exception as e:

            st.error(f"AI Assistant Error: {e}")
            st.info(
                "Check that GROQ_API_KEY is configured in Streamlit Secrets, "
                "the groq package is installed, and the API key is valid."
            )

    if st.button("🗑️ Clear AI Conversation"):

        st.session_state.career_messages = []

        st.rerun()

# =========================================================
# POWER BI DASHBOARD
# =========================================================

elif page == "📈 Power BI Dashboard":

    st.header("📈 Power BI Dashboard")

    st.write(
        "Connect your published Power BI report."
    )

    powerbi_url = st.text_input(
        "Power BI Embed URL"
    )

    if powerbi_url:

        if powerbi_url.startswith("https://"):

            st.components.v1.iframe(
                powerbi_url,
                height=700,
                scrolling=True
            )

        else:
            st.error("Please enter a valid HTTPS URL.")

    else:
        st.info("Enter your Power BI dashboard embed URL.")

# =========================================================
# FOOTER
# =========================================================

st.sidebar.divider()

st.sidebar.write("🎓 Student Placement AI System")

st.sidebar.caption(
    "Machine Learning | Data Analytics | AI Career Mentor"
)

st.caption(
    "Student Placement Analytics & AI Prediction System"
)
