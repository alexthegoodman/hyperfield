Feature: Yumon loop1 (Burn-trained: Engram + looped core), f32 / int8 / int4 on WebGPU
  Needs public/models/yumon-loop1 from yumon-pet export_dec_safetensors (model.safetensors,
  reference.json, eval.json), then npm run quantize:yumon -- public/models/yumon-loop1.

  Scenario: f32, int8 and int4 side by side
    Given the Yumon comparison page is open with "backend=webgpu&model=/models/yumon-loop1/"
    When I start the comparison
    And the comparison has finished
    Then the f32 greedy replies match Burn's
    And the f32 held-out loss matches Burn's
    And int8 adds less than 0.01 and int4 less than 0.05 to the held-out loss
    And I record the comparison as "yumon-loop1-webgpu"
    And I save a screenshot of the comparison as "yumon-loop1-webgpu"

  Scenario: The chat page runs the loop1 int4 weights
    Given the Yumon page is open with "backend=webgpu&model=/models/yumon-loop1/&quant=int4&memory=0&temperature=0&max=40&prompt=What is the universe?&prompt=Tell me about friendship."
    When I click Load model
    And Yumon has answered 2 prompts
    And every reply matches the comparison's int4 greedy reply
    And I record the Yumon result as "yumon-loop1-chat-int4"
