"""
Chemistry RAG Pipeline Evaluation Questions
Comprehensive set of questions covering IUPAC Green Book content
"""

from typing import Dict, List, Any

# Chemistry evaluation questions with expected keywords
CHEMISTRY_QUESTIONS = {
    # Category 1: Direct Factual Retrieval (15 Questions)
    "factual_1": {
        "question": "What is the defined value of the Avogadro constant, NA?",
        "expected_keywords": ["6.022 140 76 x 10²³", "mol⁻¹"],
        "category": "Direct Factual Retrieval",
        "difficulty": "Easy"
    },
    "factual_2": {
        "question": "What is the SI base unit for luminous intensity and what is its symbol?",
        "expected_keywords": ["candela", "cd"],
        "category": "Direct Factual Retrieval",
        "difficulty": "Easy"
    },
    "factual_3": {
        "question": "According to the table of fundamental constants, what quantity is represented by the symbol me?",
        "expected_keywords": ["electron mass"],
        "category": "Direct Factual Retrieval",
        "difficulty": "Easy"
    },
    "factual_4": {
        "question": "What is the SI unit for dynamic viscosity?",
        "expected_keywords": ["Pa s", "Pascal second"],
        "category": "Direct Factual Retrieval",
        "difficulty": "Easy"
    },
    "factual_5": {
        "question": "The text defines the Faraday constant, F, as a product of two other constants. What are they?",
        "expected_keywords": ["Avogadro constant", "elementary charge", "NA", "e"],
        "category": "Direct Factual Retrieval",
        "difficulty": "Medium"
    },
    "factual_6": {
        "question": "What does the SI prefix 'femto' represent as a submultiple?",
        "expected_keywords": ["10⁻¹⁵", "f"],
        "category": "Direct Factual Retrieval",
        "difficulty": "Easy"
    },
    "factual_7": {
        "question": "What is the recommended symbol for the quantity 'surface tension'?",
        "expected_keywords": ["γ", "σ"],
        "category": "Direct Factual Retrieval",
        "difficulty": "Easy"
    },
    "factual_8": {
        "question": "What is the definition of the mole, according to section 4.10?",
        "expected_keywords": ["amount of substance", "n=N/NA"],
        "category": "Direct Factual Retrieval",
        "difficulty": "Medium"
    },
    "factual_9": {
        "question": "What is the value of the standard atmosphere (atm) expressed in Pascals (Pa)?",
        "expected_keywords": ["101 325", "Pa"],
        "category": "Direct Factual Retrieval",
        "difficulty": "Easy"
    },
    "factual_10": {
        "question": "In electrochemistry, what is the recommended symbol for the Faraday constant?",
        "expected_keywords": ["F"],
        "category": "Direct Factual Retrieval",
        "difficulty": "Easy"
    },
    "factual_11": {
        "question": "What is the definition of the Helmholtz energy, A?",
        "expected_keywords": ["A = U - TS", "internal energy", "temperature", "entropy"],
        "category": "Direct Factual Retrieval",
        "difficulty": "Medium"
    },
    "factual_12": {
        "question": "What is the definition of the Reynolds number, Re?",
        "expected_keywords": ["Re = ρvl/η", "density", "speed", "length", "viscosity"],
        "category": "Direct Factual Retrieval",
        "difficulty": "Medium"
    },
    "factual_13": {
        "question": "What is the SI unit for the quantity 'magnetic flux density'?",
        "expected_keywords": ["T", "tesla"],
        "category": "Direct Factual Retrieval",
        "difficulty": "Easy"
    },
    "factual_14": {
        "question": "What value is defined as the zero of the Celsius scale?",
        "expected_keywords": ["273.15 K"],
        "category": "Direct Factual Retrieval",
        "difficulty": "Easy"
    },
    "factual_15": {
        "question": "What are the names of the seven base quantities in the International System of Quantities (ISQ)?",
        "expected_keywords": ["length", "mass", "time", "electric current", "thermodynamic temperature", "amount of substance", "luminous intensity"],
        "category": "Direct Factual Retrieval",
        "difficulty": "Medium"
    },

    # Category 2: Symbol & Notation Interpretation (15 Questions)
    "symbol_1": {
        "question": "How should the symbol for a physical quantity, such as pressure (p), be printed according to the general rules? (e.g., italic, roman, bold)",
        "expected_keywords": ["italic", "sloping"],
        "category": "Symbol & Notation Interpretation",
        "difficulty": "Easy"
    },
    "symbol_2": {
        "question": "How should the symbol for a unit, such as the pascal (Pa), be printed?",
        "expected_keywords": ["roman", "upright"],
        "category": "Symbol & Notation Interpretation",
        "difficulty": "Easy"
    },
    "symbol_3": {
        "question": "In the symbol ΔfH⊖, what do the subscript 'f' and the superscript '⊖' signify?",
        "expected_keywords": ["formation", "standard"],
        "category": "Symbol & Notation Interpretation",
        "difficulty": "Medium"
    },
    "symbol_4": {
        "question": "In an electrochemical cell diagram, what does a double dashed vertical bar (||) represent?",
        "expected_keywords": ["liquid junction", "potential eliminated"],
        "category": "Symbol & Notation Interpretation",
        "difficulty": "Medium"
    },
    "symbol_5": {
        "question": "In spectroscopy, what is the meaning of a prime (') and a double prime (\") when labeling a transition?",
        "expected_keywords": ["upper state", "lower state"],
        "category": "Symbol & Notation Interpretation",
        "difficulty": "Medium"
    },
    "symbol_6": {
        "question": "What is the meaning of the letter symbol (g) appended to a chemical formula, for example in H2O(g)?",
        "expected_keywords": ["gas", "vapor", "state of aggregation"],
        "category": "Symbol & Notation Interpretation",
        "difficulty": "Easy"
    },
    "symbol_7": {
        "question": "Explain the meaning of the left superscript in the nuclide notation 14C.",
        "expected_keywords": ["mass number", "nucleon number"],
        "category": "Symbol & Notation Interpretation",
        "difficulty": "Easy"
    },
    "symbol_8": {
        "question": "In the context of transport properties, what is the difference between flux (qm) and flux density (Jm)?",
        "expected_keywords": ["flux is rate of change (dm/dt)", "flux density is flux per area (qₘ/A)"],
        "category": "Symbol & Notation Interpretation",
        "difficulty": "Hard"
    },
    "symbol_9": {
        "question": "For a chemical reaction, what is the sign convention for the stoichiometric number (νj) for reactants versus products?",
        "expected_keywords": ["negative for reactants", "positive for products"],
        "category": "Symbol & Notation Interpretation",
        "difficulty": "Medium"
    },
    "symbol_10": {
        "question": "What is the notation for a P-branch in a rotational band, and what change in the quantum number J does it represent?",
        "expected_keywords": ["P-branch", "ΔJ = -1"],
        "category": "Symbol & Notation Interpretation",
        "difficulty": "Hard"
    },
    "symbol_11": {
        "question": "How is a standard state commonly denoted in chemical thermodynamics?",
        "expected_keywords": ["superscript", "plimsoll", "⊖", "circle", "°"],
        "category": "Symbol & Notation Interpretation",
        "difficulty": "Medium"
    },
    "symbol_12": {
        "question": "What is the difference between the symbols Cp and cp for heat capacity?",
        "expected_keywords": ["Cp is heat capacity", "cp is specific heat capacity", "divided by mass"],
        "category": "Symbol & Notation Interpretation",
        "difficulty": "Medium"
    },
    "symbol_13": {
        "question": "In quantum mechanics, what does the circumflex (hat) over a symbol, such as p̂, signify?",
        "expected_keywords": ["operator", "distinguish from algebraic quantity"],
        "category": "Symbol & Notation Interpretation",
        "difficulty": "Medium"
    },
    "symbol_14": {
        "question": "In the context of NMR, what does the symbol J(13C,H) represent?",
        "expected_keywords": ["nuclear spin-spin coupling", "between carbon-13 and hydrogen"],
        "category": "Symbol & Notation Interpretation",
        "difficulty": "Hard"
    },
    "symbol_15": {
        "question": "How is a negative number indicated in the Miller indices for a crystal plane, for example, (110)?",
        "expected_keywords": ["bar over the number"],
        "category": "Symbol & Notation Interpretation",
        "difficulty": "Medium"
    },

    # Category 3: Conceptual Understanding & Rule Application (10 Questions)
    "conceptual_1": {
        "question": "Explain the difference between an extensive and an intensive quantity, providing one example of each from the text.",
        "expected_keywords": ["extensive is additive (mass, volume)", "intensive is independent of system size (temperature, pressure)"],
        "category": "Conceptual Understanding & Rule Application",
        "difficulty": "Medium"
    },
    "conceptual_2": {
        "question": "What is the principle of 'quantity calculus' as described in the manual?",
        "expected_keywords": ["manipulating physical quantities", "numerical values", "units by rules of algebra"],
        "category": "Conceptual Understanding & Rule Application",
        "difficulty": "Hard"
    },
    "conceptual_3": {
        "question": "According to the rules for symbols for units, should a full stop be used after a unit symbol (e.g., '10 cm.')?",
        "expected_keywords": ["no", "should not be followed by a full stop", "except at end of a sentence"],
        "category": "Conceptual Understanding & Rule Application",
        "difficulty": "Easy"
    },
    "conceptual_4": {
        "question": "The text warns that the word 'molar' can have different meanings. Describe its general meaning and one alternative meaning that should be avoided.",
        "expected_keywords": ["general is divided by amount of substance", "avoid meaning mol dm⁻³"],
        "category": "Conceptual Understanding & Rule Application",
        "difficulty": "Medium"
    },
    "conceptual_5": {
        "question": "What is the 'Stockholm Convention' of 1953 in electrochemistry?",
        "expected_keywords": ["sign and notation conventions"],
        "category": "Conceptual Understanding & Rule Application",
        "difficulty": "Medium"
    },
    "conceptual_6": {
        "question": "What is the definition of a 'coherent system of units'?",
        "expected_keywords": ["equations between numerical values have same form as equations between quantities", "avoids numerical factors between units"],
        "category": "Conceptual Understanding & Rule Application",
        "difficulty": "Hard"
    },
    "conceptual_7": {
        "question": "In the context of reporting uncertainty, what is the difference between a Type A and a Type B evaluation?",
        "expected_keywords": ["Type A is statistical methods", "Type B is other means (e.g., prior knowledge, specifications)"],
        "category": "Conceptual Understanding & Rule Application",
        "difficulty": "Medium"
    },
    "conceptual_8": {
        "question": "According to the preface, why is it critical to always state the unit alongside the numerical value of a physical quantity?",
        "expected_keywords": ["value of physical quantity is a product of numerical value and a unit", "neglect can decide life and death", "avoid ambiguity"],
        "category": "Conceptual Understanding & Rule Application",
        "difficulty": "Medium"
    },
    "conceptual_9": {
        "question": "What is the definition of the standard state for a gaseous substance?",
        "expected_keywords": ["hypothetical state", "pure substance", "standard pressure p°", "ideal gas behavior"],
        "category": "Conceptual Understanding & Rule Application",
        "difficulty": "Medium"
    },
    "conceptual_10": {
        "question": "In chemical kinetics, what is the 'molecularity' of an elementary reaction?",
        "expected_keywords": ["number of relevant reactant particles", "one step"],
        "category": "Conceptual Understanding & Rule Application",
        "difficulty": "Medium"
    },

    # Category 4: Data Combination & Conversion (10 Questions)
    "conversion_1": {
        "question": "Using the provided conversion factors, convert a pressure of 1 atmosphere (atm) to Torr.",
        "expected_keywords": ["760", "Torr"],
        "category": "Data Combination & Conversion",
        "difficulty": "Easy"
    },
    "conversion_2": {
        "question": "What is the relationship between the rydberg (Ry) and the hartree (Eh)?",
        "expected_keywords": ["Ry = Eₕ/2", "half"],
        "category": "Data Combination & Conversion",
        "difficulty": "Easy"
    },
    "conversion_3": {
        "question": "Calculate the molar mass of liquid water, H2O(l), given the relative atomic masses Ar(H)≈1 and Ar(O)≈16, and the definition of the molar mass constant Mu.",
        "expected_keywords": ["18 g/mol", "M = Mr x Mu", "sum of relative atomic masses (1+1+16)"],
        "category": "Data Combination & Conversion",
        "difficulty": "Medium"
    },
    "conversion_4": {
        "question": "According to the text, what is the relationship between the molar Napierian absorption coefficient (κ) and the molar decadic absorption coefficient (ϵ)?",
        "expected_keywords": ["related by natural logarithm of 10", "κ = ε ln(10)"],
        "category": "Data Combination & Conversion",
        "difficulty": "Hard"
    },
    "conversion_5": {
        "question": "Using the definitions provided, express the Gibbs energy (G) in terms of Internal Energy (U), Temperature (T), Entropy (S), Pressure (p), and Volume (V).",
        "expected_keywords": ["G = U + pV - TS"],
        "category": "Data Combination & Conversion",
        "difficulty": "Medium"
    },
    "conversion_6": {
        "question": "What is the relationship between the speed of light in a medium (c), the speed of light in vacuum (c0), and the refractive index (n)?",
        "expected_keywords": ["c = c₀/n", "n = c₀/c"],
        "category": "Data Combination & Conversion",
        "difficulty": "Easy"
    },
    "conversion_7": {
        "question": "What is the difference between the dissociation energy from the ground state (D0) and from the potential minimum (De)?",
        "expected_keywords": ["D0 is from the ground state", "De is from the potential minimum"],
        "category": "Data Combination & Conversion",
        "difficulty": "Medium"
    },
    "conversion_8": {
        "question": "Based on the definitions, what is the simple mathematical relationship between frequency (ν) and period (T)?",
        "expected_keywords": ["ν = 1/T", "reciprocal", "inverse"],
        "category": "Data Combination & Conversion",
        "difficulty": "Easy"
    },
    "conversion_9": {
        "question": "Express the definition of the Schmidt number (Sc) in terms of viscosity (η), density (ρ), and the diffusion coefficient (D).",
        "expected_keywords": ["Sc = η/ρD"],
        "category": "Data Combination & Conversion",
        "difficulty": "Medium"
    },
    "conversion_10": {
        "question": "What is the numerical conversion factor to convert an energy value from electronvolts (eV) to kilojoules per mole (kJ mol⁻¹)?",
        "expected_keywords": ["96.485 33"],
        "category": "Data Combination & Conversion",
        "difficulty": "Medium"
    },

    # Category 5: Conversion & Numerical Reasoning (10 Questions) - NEW
    "conv_num_1": {
        "question": "Convert 1 atm into bar.",
        "expected_keywords": ["1.01325 bar"],
        "category": "Conversion & Numerical Reasoning",
        "difficulty": "Easy"
    },
    "conv_num_2": {
        "question": "How many nanometers are in 1 Å?",
        "expected_keywords": ["0.1 nm"],
        "category": "Conversion & Numerical Reasoning",
        "difficulty": "Easy"
    },
    "conv_num_3": {
        "question": "Convert 298 K into °C.",
        "expected_keywords": ["25 °C"],
        "category": "Conversion & Numerical Reasoning",
        "difficulty": "Easy"
    },
    "conv_num_4": {
        "question": "Express 1 molar solution in mol L⁻¹ and mol m⁻³.",
        "expected_keywords": ["1 mol·L⁻¹", "1000 mol·m⁻³"],
        "category": "Conversion & Numerical Reasoning",
        "difficulty": "Medium"
    },
    "conv_num_5": {
        "question": "Convert 1 g cm⁻³ density into kg m⁻³.",
        "expected_keywords": ["1000 kg·m⁻³"],
        "category": "Conversion & Numerical Reasoning",
        "difficulty": "Easy"
    },
    "conv_num_6": {
        "question": "If the gas constant R = 8.314 J mol⁻¹ K⁻¹, convert it into L bar K⁻¹ mol⁻¹.",
        "expected_keywords": ["0.08314 L·bar·K⁻¹·mol⁻¹"],
        "category": "Conversion & Numerical Reasoning",
        "difficulty": "Medium"
    },
    "conv_num_7": {
        "question": "Convert 1 C (coulomb) into elementary charges.",
        "expected_keywords": ["6.242 × 10¹⁸ e"],
        "category": "Conversion & Numerical Reasoning",
        "difficulty": "Medium"
    },
    "conv_num_8": {
        "question": "How many joules are in 1 kcal?",
        "expected_keywords": ["4184 J"],
        "category": "Conversion & Numerical Reasoning",
        "difficulty": "Easy"
    },
    "conv_num_9": {
        "question": "Convert 1 Debye into C·m.",
        "expected_keywords": ["3.336 × 10⁻³⁰ C·m"],
        "category": "Conversion & Numerical Reasoning",
        "difficulty": "Hard"
    },
    "conv_num_10": {
        "question": "Express 1 nm³ in liters.",
        "expected_keywords": ["1 × 10⁻²⁴ L"],
        "category": "Conversion & Numerical Reasoning",
        "difficulty": "Hard"
    },

    # Category 6: Quantum Mechanics & Quantum Chemistry (10 Questions) - NEW
    "quantum_1": {
        "question": "What does the symbol ψ represent in quantum chemistry?",
        "expected_keywords": ["wavefunction", "probability amplitude"],
        "category": "Quantum Mechanics & Quantum Chemistry",
        "difficulty": "Easy"
    },
    "quantum_2": {
        "question": "Write the expression for the commutator [x, pₓ].",
        "expected_keywords": ["iħ", "non-commutativity"],
        "category": "Quantum Mechanics & Quantum Chemistry",
        "difficulty": "Medium"
    },
    "quantum_3": {
        "question": "What physical constant does ħ represent, and what is its value in SI units?",
        "expected_keywords": ["reduced Planck constant", "1.054 × 10⁻³⁴ J·s"],
        "category": "Quantum Mechanics & Quantum Chemistry",
        "difficulty": "Easy"
    },
    "quantum_4": {
        "question": "What does the principal quantum number n describe?",
        "expected_keywords": ["energy level", "shell", "size of orbital"],
        "category": "Quantum Mechanics & Quantum Chemistry",
        "difficulty": "Easy"
    },
    "quantum_5": {
        "question": "Define the symbol μ in the context of reduced mass.",
        "expected_keywords": ["m₁m₂/(m₁ + m₂)"],
        "category": "Quantum Mechanics & Quantum Chemistry",
        "difficulty": "Medium"
    },
    "quantum_6": {
        "question": "What is the physical meaning of the Hamiltonian operator Ĥ?",
        "expected_keywords": ["total energy", "kinetic + potential energy"],
        "category": "Quantum Mechanics & Quantum Chemistry",
        "difficulty": "Medium"
    },
    "quantum_7": {
        "question": "Write the expression for the de Broglie wavelength.",
        "expected_keywords": ["λ = h/p"],
        "category": "Quantum Mechanics & Quantum Chemistry",
        "difficulty": "Easy"
    },
    "quantum_8": {
        "question": "Which operator corresponds to the observable momentum in quantum mechanics?",
        "expected_keywords": ["-iħ∇", "momentum operator"],
        "category": "Quantum Mechanics & Quantum Chemistry",
        "difficulty": "Medium"
    },
    "quantum_9": {
        "question": "Explain the difference between ⟨ψ|A|ψ⟩ and |ψ⟩.",
        "expected_keywords": ["expectation value", "operator", "state vector"],
        "category": "Quantum Mechanics & Quantum Chemistry",
        "difficulty": "Hard"
    },
    "quantum_10": {
        "question": "What does the term 'basis set' mean in computational chemistry?",
        "expected_keywords": ["functions", "orbitals", "expansion of wavefunction"],
        "category": "Quantum Mechanics & Quantum Chemistry",
        "difficulty": "Hard"
    },

    # Category 7: Thermodynamics & Statistical Mechanics (10 Questions) - NEW
    "thermo_1": {
        "question": "What does ΔG represent, and what is its SI unit?",
        "expected_keywords": ["Gibbs free energy", "J·mol⁻¹"],
        "category": "Thermodynamics & Statistical Mechanics",
        "difficulty": "Easy"
    },
    "thermo_2": {
        "question": "Write the Gibbs–Helmholtz equation.",
        "expected_keywords": ["ΔG = ΔH - TΔS"],
        "category": "Thermodynamics & Statistical Mechanics",
        "difficulty": "Medium"
    },
    "thermo_3": {
        "question": "Define chemical potential μ and its significance.",
        "expected_keywords": ["partial molar Gibbs free energy", "driving force", "J·mol⁻¹"],
        "category": "Thermodynamics & Statistical Mechanics",
        "difficulty": "Medium"
    },
    "thermo_4": {
        "question": "What does Cp represent, and how does it differ from Cv?",
        "expected_keywords": ["heat capacity at constant pressure", "constant volume", "Cp > Cv"],
        "category": "Thermodynamics & Statistical Mechanics",
        "difficulty": "Medium"
    },
    "thermo_5": {
        "question": "Express the Boltzmann distribution formula.",
        "expected_keywords": ["e^(−E/kT)", "probability", "partition function"],
        "category": "Thermodynamics & Statistical Mechanics",
        "difficulty": "Hard"
    },
    "thermo_6": {
        "question": "What is the physical meaning of partition function Q?",
        "expected_keywords": ["sum over states", "probability normalization"],
        "category": "Thermodynamics & Statistical Mechanics",
        "difficulty": "Hard"
    },
    "thermo_7": {
        "question": "Write the relationship between enthalpy (H), internal energy (U), pressure (p), and volume (V).",
        "expected_keywords": ["H = U + pV"],
        "category": "Thermodynamics & Statistical Mechanics",
        "difficulty": "Easy"
    },
    "thermo_8": {
        "question": "What is the third law of thermodynamics?",
        "expected_keywords": ["entropy → 0 at 0 K"],
        "category": "Thermodynamics & Statistical Mechanics",
        "difficulty": "Medium"
    },
    "thermo_9": {
        "question": "State the Clausius–Clapeyron equation.",
        "expected_keywords": ["dP/dT = ΔH/(TΔV)"],
        "category": "Thermodynamics & Statistical Mechanics",
        "difficulty": "Hard"
    },
    "thermo_10": {
        "question": "Define entropy in statistical mechanics terms.",
        "expected_keywords": ["S = k ln W"],
        "category": "Thermodynamics & Statistical Mechanics",
        "difficulty": "Hard"
    },

    # Category 8: Electrochemistry & Chemical Kinetics (10 Questions) - NEW
    "electro_1": {
        "question": "What does the symbol E° represent in electrochemistry?",
        "expected_keywords": ["standard electrode potential"],
        "category": "Electrochemistry & Chemical Kinetics",
        "difficulty": "Easy"
    },
    "electro_2": {
        "question": "Write the Nernst equation for a general redox reaction.",
        "expected_keywords": ["E = E° - (RT/nF) ln Q"],
        "category": "Electrochemistry & Chemical Kinetics",
        "difficulty": "Medium"
    },
    "electro_3": {
        "question": "What is the unit of conductivity (κ)?",
        "expected_keywords": ["S·m⁻¹", "Siemens per meter"],
        "category": "Electrochemistry & Chemical Kinetics",
        "difficulty": "Easy"
    },
    "electro_4": {
        "question": "Define the transference number.",
        "expected_keywords": ["fraction of current", "ion contribution"],
        "category": "Electrochemistry & Chemical Kinetics",
        "difficulty": "Medium"
    },
    "electro_5": {
        "question": "What is the difference between galvanic and electrolytic cells?",
        "expected_keywords": ["spontaneous", "non-spontaneous", "energy producing", "energy consuming"],
        "category": "Electrochemistry & Chemical Kinetics",
        "difficulty": "Easy"
    },
    "electro_6": {
        "question": "Write the Arrhenius equation and define each parameter.",
        "expected_keywords": ["k = A e^(−Ea/RT)", "rate constant", "activation energy"],
        "category": "Electrochemistry & Chemical Kinetics",
        "difficulty": "Medium"
    },
    "electro_7": {
        "question": "Explain the significance of the rate-determining step.",
        "expected_keywords": ["slowest step", "controls reaction rate"],
        "category": "Electrochemistry & Chemical Kinetics",
        "difficulty": "Medium"
    },
    "electro_8": {
        "question": "What is the relationship between diffusion coefficient D and mobility μ (Einstein relation)?",
        "expected_keywords": ["D = μkT/q"],
        "category": "Electrochemistry & Chemical Kinetics",
        "difficulty": "Hard"
    },
    "electro_9": {
        "question": "What does the Faraday constant represent, and what is its value?",
        "expected_keywords": ["charge per mole of electrons", "96485 C·mol⁻¹"],
        "category": "Electrochemistry & Chemical Kinetics",
        "difficulty": "Easy"
    },
    "electro_10": {
        "question": "Define overpotential and its role in electrochemical reactions.",
        "expected_keywords": ["extra potential", "kinetic barrier", "electrode reaction"],
        "category": "Electrochemistry & Chemical Kinetics",
        "difficulty": "Medium"
    }
}

def get_questions_by_category(category: str = None) -> Dict[str, Any]:
    """Get questions filtered by category"""
    if category is None:
        return CHEMISTRY_QUESTIONS
    
    filtered_questions = {}
    for qid, qdata in CHEMISTRY_QUESTIONS.items():
        if qdata["category"] == category:
            filtered_questions[qid] = qdata
    
    return filtered_questions

def get_questions_by_difficulty(difficulty: str = None) -> Dict[str, Any]:
    """Get questions filtered by difficulty"""
    if difficulty is None:
        return CHEMISTRY_QUESTIONS
    
    filtered_questions = {}
    for qid, qdata in CHEMISTRY_QUESTIONS.items():
        if qdata["difficulty"] == difficulty:
            filtered_questions[qid] = qdata
    
    return filtered_questions

def get_random_question_subset(n: int = 10, category: str = None, difficulty: str = None) -> Dict[str, Any]:
    """Get a random subset of questions"""
    import random
    
    available_questions = CHEMISTRY_QUESTIONS
    
    if category:
        available_questions = get_questions_by_category(category)
    
    if difficulty:
        available_questions = get_questions_by_difficulty(difficulty)
    
    if n >= len(available_questions):
        return available_questions
    
    question_ids = random.sample(list(available_questions.keys()), n)
    return {qid: available_questions[qid] for qid in question_ids}

def get_question_statistics() -> Dict[str, Any]:
    """Get statistics about the question set"""
    stats = {
        "total_questions": len(CHEMISTRY_QUESTIONS),
        "categories": {},
        "difficulties": {}
    }
    
    for qdata in CHEMISTRY_QUESTIONS.values():
        category = qdata["category"]
        difficulty = qdata["difficulty"]
        
        stats["categories"][category] = stats["categories"].get(category, 0) + 1
        stats["difficulties"][difficulty] = stats["difficulties"].get(difficulty, 0) + 1
    
    return stats

def print_question_summary():
    """Print a summary of all questions"""
    stats = get_question_statistics()
    
    print("🧪 Chemistry RAG Pipeline - Question Summary")
    print("=" * 60)
    print(f"Total Questions: {stats['total_questions']}")
    print()
    
    print("📊 By Category:")
    for category, count in stats["categories"].items():
        print(f"   {category}: {count} questions")
    
    print()
    print("📊 By Difficulty:")
    for difficulty, count in stats["difficulties"].items():
        print(f"   {difficulty}: {count} questions")
    
    print()
    print("🎯 Question Categories:")
    print("   1. Direct Factual Retrieval - Basic facts and values")
    print("   2. Symbol & Notation Interpretation - Understanding symbols and conventions")
    print("   3. Conceptual Understanding & Rule Application - Applying rules and concepts")
    print("   4. Data Combination & Conversion - Calculations and relationships")
    print("   5. Conversion & Numerical Reasoning - Unit conversions and calculations")
    print("   6. Quantum Mechanics & Quantum Chemistry - Quantum concepts and operators")
    print("   7. Thermodynamics & Statistical Mechanics - Energy and statistical concepts")
    print("   8. Electrochemistry & Chemical Kinetics - Electrochemical and kinetic processes")

if __name__ == "__main__":
    print_question_summary()

