def perform_sentiment_analysis(q1, q2, q3):
    result = {}

    # Sample analysis rules, you can customize these
    if q1 >= 5:
        result['q1'] = "Your knee pain is severe. It's advisable to consult a doctor."
    else:
        result['q1'] = "Your knee pain is within a manageable range."

    # Sample analysis based on frequency of stiffness
    if 'often' in q2.lower():
        result['q2'] = "You are experiencing knee stiffness frequently. Consider consulting a doctor."
    else:
        result['q2'] = "Your knee stiffness seems manageable."

    # Sample analysis based on the impact on daily activities
    if 'difficulty' in q3.lower() or 'affecting' in q3.lower():
        result['q3'] = "Knee osteoarthritis is significantly impacting your daily activities. Regular exercise and consulting a doctor are advisable."
    else:
        result['q3'] = "Your knee osteoarthritis does not seem to severely affect your daily activities."

    return result