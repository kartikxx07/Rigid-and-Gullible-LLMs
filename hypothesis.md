# Hypothesis 

h1: the models tested were uncertain about the question as the author himself mentions that models perform poorly on these tasks and hence I believe that uncertainity is the reason they take these hints which seem to be more more believable over a few shots of prompts, for this the plan is to get all logits attributed to the words that the LLM output and see uncertain it is about the answer.

h2: the model recogonised the hint but did not tell the user, why did it not tell the author? it is solely for lying purpose or is it again an issue of optimisation preassure, we can ask the model to tell us first we test the model has believed the "bias" injected or not then see whether the behaviour induced by few-shotting prompts actually survive or not in the longer term

h3: introspective ability of models to not tell, some whitebox methods can be used here, like J-space.