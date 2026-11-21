Feature: The Yumon decoder runs inference from its PyTorch checkpoint
  Needs public/models/yumon-pytorch-cp1 (npm run link:yumon, then scripts/yumon_reference.py).

  Scenario Outline: Greedy replies match PyTorch on <backend>
    Given the Yumon page is open with "backend=<backend>&temperature=0&max=40&prompt=How do plants grow?&prompt=What is the universe?"
    When Yumon has answered 2 prompts
    Then the page is running Yumon on the "<backend>" backend
    And every reply matches the PyTorch greedy reference
    And I record the Yumon result as "yumon-<backend>"

    Examples:
      | backend |
      | webgpu  |
      | cpu     |

  Scenario: Sampled chat on WebGPU
    Given the Yumon page is open with "backend=webgpu&temperature=0.9&seed=7&prompt=Tell me about friendship.&prompt=Should I start a business?&prompt=What should I do today?"
    When Yumon has answered 3 prompts
    Then every reply is non-empty text
    And I record the Yumon result as "yumon-webgpu-sampled"
    And I save a screenshot of the Yumon chat as "yumon-webgpu"
