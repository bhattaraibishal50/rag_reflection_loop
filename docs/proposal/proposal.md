# Evaluating Multi-Agent Reflection Loops for Reducing Hallucinations in Multimodal Agricultural Diagnostics

> Text version of the original proposal, [proposal.pdf](proposal.pdf). This is a historical
> document: leave its wording as is. What the project did differently is in
> [changes.md](changes.md).

## Abbreviations

- MLLMs - Multimodal Large Language Models
- RAG - Retrieval-Augmented Generation
- CNNs - Convolutional Neural Networks
- ViTs - Vision Transformers

## Abstract

The integration of Multimodal Large Language Models (MLLMs) with Retrieval-Augmented Generation (RAG) offers a transformative approach to digital agricultural diagnostics. However, these systems frequently suffer from "hallucinations," where the model prioritizes its internal parametric memory or retrieved text over conflicting visual evidence in a user-provided image. In the high-stakes domain of crop pathology, such errors can lead to incorrect treatment recommendations and catastrophic yield loss.

**Objective:** This research investigates the effectiveness of an autonomous “Multi-Agent Reflection Loop" as a hallucination mitigation strategy. Unlike standard "single-pass" pipelines, the proposed architecture employs a stateful "Actor-Critic" framework designed to identify and resolve discrepancies between visual symptoms and retrieved agronomic data before a final diagnosis is rendered.

**Methodology:** This study benchmarks two distinct diagnostic pipelines: (1) a baseline single-pass RAG system and (2) a multi-agent system featuring a dedicated "Reflector" agent. This Reflector agent employs a chain-of-thought verification process to cross-reference image features against RAG-sourced data. The experimental evaluation leverages 100 "adversarial" cases from the PlantVillage and MIRAGE datasets, targeting diseases with high visual similarity but divergent treatment protocols.

## Introduction

The global agricultural landscape in 2025 is increasingly defined by the dual pressures of climate-driven crop volatility and the urgent need for precise resource management. As small-scale and commercial farmers alike move toward digital transformation, the integration of Multimodal Large Language Models (MLLMs) has emerged as a cornerstone for accessible, mobile-first crop diagnostics. By combining high-resolution computer vision with the vast knowledge repositories available through Retrieval-Augmented Generation (RAG), these systems aim to provide expert-level pathological insights through a standard smartphone interface.

Despite the impressive reasoning capabilities of state-of-the-art models like Google Gemini and GPT-4o, a critical technical barrier remains: modality misalignment hallucinations. In a single-pass RAG architecture, the model often over-prioritizes its internal parametric memory or the retrieved textual documentation at the expense of the visual evidence provided in the user’s photograph. For instance, a model may correctly retrieve data regarding a common fungal infection but ignore specific visual markers in the image that indicate a bacterial pathogen. In the context of agriculture, such diagnostic errors are not merely technical failures; they lead to the incorrect application of fertilizers or pesticides, resulting in wasted capital, environmental degradation, and catastrophic yield loss.

To address this "trust gap," current research in AI engineering is shifting toward “Agentic Workflows”. Instead of a passive, linear processing path, agentic systems utilize iterative reasoning loops where multiple specialized AI agents collaborate to verify information. A "Reflection Loop" introduces a systematic layer of self-critique, allowing a secondary agent to act as a "Critic" that identifies contradictions between visual symptoms and textual facts before a final recommendation is delivered to the farmer.

This thesis investigates the effectiveness of these “Multi-Agent Reflection Loops” in mitigating factual hallucinations within agricultural diagnostics. By benchmarking a stateful Actor-Critic architecture against traditional single-pass RAG pipelines, this research seeks to quantify the reliability gains provided by autonomous self-correction. Ultimately, this work aims to provide a technical framework for high-fidelity, reliable AI assistants that can be trusted in the high-stakes environment of global food production.

## Literature review

Early research in digital agriculture focused primarily on Single-Modal Deep Learning, utilizing Convolutional Neural Networks (CNNs) such as ResNet and MobileNet for disease classification. While these models achieved high accuracy in laboratory settings like the PlantVillage dataset, they often failed in "in-the-wild" conditions due to variable lighting and complex backgrounds. By 2025, the focus shifted toward Vision Transformers (ViTs) and Multimodal Large Language Models (MLLMs), which allowed for a more holistic understanding of crop health by integrating visual symptoms with textual context.

Retrieval-Augmented Generation (RAG) has become the standard for grounding LLMs in domain-specific knowledge, such as agronomic manuals. However, recent surveys identify a critical failure mode: Modality Misalignment. This occurs when the RAG component retrieves correct textual data (e.g., about Early Blight), but the LLM ignores contradictory visual evidence in the image (e.g., signs of Septoria) to produce a plausible but incorrect diagnosis. Traditional RAG is "single-pass," meaning it lacks a mechanism to re-evaluate the retrieved information if it conflicts with the visual input.

In 2025, the paradigm shifted from "passive models" to "Agentic AI." Unlike traditional AI, agentic systems can set goals, use tools, and operate autonomously (Murugesan, 2025). Emerging frameworks like MultiRAG and MEGA-RAG have introduced multi-source evidence retrieval and "confidence filtering" to mitigate hallucinations in legal and healthcare sectors. In agriculture, recent studies have begun assigning specific roles to agents—such as soil monitoring or weather sensing—allowing for real-time, decentralized decision-making.

The most advanced strategy for hallucination mitigation in 2026 is Self-Reflection. Drawing from the Actor-Critic framework in Reinforcement Learning, research has shown that a "Critic" agent can identify errors in an "Actor" agent's initial output by performing post-hoc verification. While these reflection loops have been applied to call-center transcripts and coding tasks, their application in multimodal agricultural diagnostics remains a nascent field. This thesis addresses the gap by evaluating whether such loops can resolve the specific visual-textual contradictions inherent in field-based crop pathology.

## Research Gap

While current literature supports the use of RAG for agricultural knowledge and Multi-Agent systems for task automation, there is a distinct lack of empirical evidence regarding:

1. How Reflection Loops specifically reduce hallucinations caused by visual ambiguity in plants.
2. The computational trade-off between the increased accuracy of agentic loops and the latency requirements of mobile-first agricultural tools.

## Methodology

This research employs a comparative experimental design to evaluate the efficacy of Multi-Agent Reflection Loops in mitigating hallucinations. The study will contrast a standard, single-pass Retrieval-Augmented Generation (RAG) pipeline (Baseline) against an iterative, multi-agent reasoning framework (Experimental System).

### 1. System Architecture

The research methodology follows a Comparative Experimental Design, contrasting a static baseline with an iterative agentic workflow.

#### 1.1 Technical Architecture (The Actor-Critic Loop)

Using LangGraph, we will implement a stateful graph that manages the conversation and reasoning steps.

- **The Actor (Diagnostician):** A Gemini 1.5 Pro instance with a "System Role" of a Plant Pathologist. It uses a Search Tool to query the Vertex AI Vector Store.
- **The Critic (Reflector):** A high-temperature agent tasked specifically with finding "Modality Inconsistencies." It cross-references the Generator’s text against the raw pixel data of the image.
- **The Logic Loop:** If the Reflector identifies a discrepancy (e.g., “The diagnosis claims fungal rust, but the visual input lacks the characteristic orange pustules”), it triggers a "Search Refinement" command, forcing the Diagnostician to retrieve new context and revise its answer.

#### 1.2. The Knowledge Base (RAG)

- **Source Data:** PDF manuals from the FAO (Food and Agriculture Organization) and 2025 Agronomy Handbooks.
- **Vectorization:** Google Vertex AI Search with Text-Embedding-004 to ensure high-dimensional semantic matching.
- **Grounding:** The system will use "Grounded Generation" to ensure every claim cited has a corresponding source in the PDF.

### 2. Data Acquisition and Knowledge Modeling

#### 2.1. Visual Benchmark Dataset (Evaluation Data)

To evaluate the system's diagnostic fidelity, a curated test suite of 100 high-resolution "adversarial" samples will be aggregated from the Tomato Leaf Dataset (2025) and the PlantVillage repository.

- **Selection Criteria:** Samples are specifically selected based on "Visual Ambiguity Factors," focusing on diseases with high morphological similarity (e.g., Early Blight vs. Septoria Leaf Spot).
- **Ground Truth Verification:** Each image in the test suite is paired with a verified pathological label to serve as the gold standard for performance benchmarking.

#### 2.2. Domain-Specific Knowledge Base (RAG)

A specialized Agronomic Vector Store will be architected using Vertex AI Search to serve as the system’s external memory.

- **Corpus Ingestion:** The index will encompass primary sources including the 2025/2026 FAO Diagnostic Handbooks and regional agricultural extension manuals.
- **Vectorization & Indexing:** Documents are processed using Text-Embedding-004, utilizing a recursive character-splitting strategy to maintain semantic coherence across chunk boundaries.

#### 2.3. Adversarial Robustness Testing

To assess the agent's ability to maintain contextual boundaries, 20% of the dataset consists of "cross-domain adversarial queries." These queries pair an image of one species (e.g., potato) with a diagnostic request for an unrelated species (e.g., corn), forcing the agent to demonstrate contextual rejection and prevent irrelevant retrieval-induced hallucinations.

### 3. Data Collection and Knowledge Base

- **Visual Data:** 100 "hard-case" samples will be curated from the Tomato Leaf Dataset (2025) and PlantVillage. These include visually ambiguous symptoms (e.g., Early Blight vs. Septoria).
- **Knowledge Base:** A domain-specific vector store will be created in Vertex AI Search, indexing 2025/2026 agricultural handbooks from the FAO and local agricultural extension services.
- **Adversarial Testing:** To assess the agent's ability to maintain contextual boundaries, 20% of the dataset consists of "cross-domain adversarial queries." These queries pair an image of one species (e.g., potato) with a diagnostic request for an unrelated species (e.g., corn), forcing the agent to demonstrate contextual rejection and prevent irrelevant retrieval-induced hallucinations.

### 4. Evaluation Framework (RAG Assessment)

This study adopts a controlled comparative framework evaluating the performance of two distinct architectural configurations across the same dataset.

**Independent Variable:** The Inference Architecture.

- **Control Group (System A):** A standard, single-pass Retrieval-Augmented Generation (RAG) pipeline.
- **Experimental Group (System B):** A Multi-Agent Reflection Loop utilizing an autonomous Actor-Critic feedback mechanism.

**Dependent Variables:**

- **Hallucination Rate (HR):** The frequency of generated claims that lack empirical support from either the visual input or the retrieved knowledge base.
- **Faithfulness Score (FS):** A metric quantifying the factual consistency of the generated response relative to the retrieved context.
- **Inference Latency:** The end-to-end temporal overhead measured in seconds per diagnostic cycle.

### 5. Project Plan

![Project plan timeline, December 2025 to February 2026](project-plan.png)

1. Data Ready and Environment setup
2. Baseline RAG Establishment
3. Develop Agentic Loop
4. Testing and analysis
5. Report Generation and Documentation

## Expected Outcomes

The primary contribution of this work is a quantitative performance analysis of self-correction mechanisms in agricultural AI. Success is measured through Faithfulness and Grounding scores using the RAG Assessment framework. Preliminary expectations suggest that while agentic reflection loops introduce a latency overhead, they significantly reduce the rate of critical diagnostic errors, providing a more robust and reliable framework for mobile-first agricultural decision-making.

## References

- Wu, W. et al. (2025). MultiRAG: A Knowledge-guided Framework for Mitigating Hallucination. arXiv:2508.03553. <https://arxiv.org/abs/2508.03553>
- Zhang, Y. et al. (2026). Agentic AI for smart and sustainable precision agriculture. Frontiers in Plant Science. <https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2025.1706428/full>
- Liu, X. et al. (2025). A Multimodal Benchmark Dataset and Model for Crop Disease Diagnosis. ECVA/ResearchGate. <https://www.researchgate.net/publication/389714714_A_Multimodal_Benchmark_Dataset_and_Model_for_Crop_Disease_Diagnosis>
- <https://data.mendeley.com/datasets/zfv4jj7855/1>
- <https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset>
