---
tags:
- sentence-transformers
- sentence-similarity
- feature-extraction
- generated_from_trainer
- dataset_size:1350
- loss:TripletLoss
base_model: BAAI/bge-small-zh-v1.5
widget:
- source_sentence: 请解释nextjs中的相关概念
  sentences:
  - 'more granular

    error.js

    special files.

    Learn more

    .

    pages/404.js

    has been replaced with the

    not-found.js

    file.

    pages/api/*

    API Routes have been replaced with the

    route.js

    (Route Handler) special file.

    Step 1: Creating the

    app

    directory

    Update to the latest Next.js version (requires 13.4 or greater):

    pnpm

    npm

    yarn

    bun

    Terminal

    pnpm

    add

    next@latest

    Then, create a new

    app'
  - 'derTracked

    onRenderTracked

    and

    renderTriggered

    onRenderTriggered

    lifecycle hooks. Both hooks will receive a debugger event which contains information
    on the dependency in question. It is recommended to place a

    debugger

    statement in the callbacks to interactively inspect the dependency:

    vue'
  - 'e2e

    ```


    The test harness looks for these environment variables:

    NEXT_TEST_DEPLOY_SCRIPT_PATH

    : Path to the executable that builds and deploys the isolated test app

    NEXT_TEST_DEPLOY_LOGS_SCRIPT_PATH

    : Path to the executable that returns build and runtime logs for that deployment

    NEXT_TEST_CLEANUP_SCRIPT_PATH'
- source_sentence: 如何在vue中实现类似功能？
  sentences:
  - 't’s state gets reset unexpectedly

    Reference

    lazy(load)

    Call

    lazy

    outside your components to declare a lazy-loaded React component:

    import

    {

    lazy

    }

    from

    ''react''

    ;

    const

    MarkdownPreview

    =

    lazy

    (

    (

    )

    =>

    import

    (

    ''./MarkdownPreview.js''

    )

    )

    ;

    See more examples below.

    Parameters

    load

    : A function that returns a

    Promise

    or another

    thenable

    (a Promise-like object with a

    then'
  - '```

    <input

    type="checkbox"

    v-model="toggle"

    true-value="yes"

    false-value="no" />

    ```


    true-value

    and

    false-value

    are Vue-specific attributes that only work with

    v-model

    . Here the

    toggle

    property''s value will be set to

    ''yes''

    when the box is checked, and set to

    ''no''

    when unchecked. You can also bind them to dynamic values using

    v-bind

    :

    template

    ```

    <input

    type="checkbox"

    v-model="toggle"

    :true-value="dynamicTrueValue"

    :false-value="dynamicFalseValue" />

    ```


    Tip

    The

    true-value

    and

    false-value

    attributes don''t affect the input''s

    value

    attribute, because browsers don''t include unchecked boxes in form submissions.
    To guarantee that one of two values is submitted in a form (e.g. "yes" or "no"),
    use radio inputs instead.

    Radio

    ​

    template'
  - 'Plugins | Vue.js

    Skip to content

    Vueconf 2026

    · Join us for all things

    Vue + AI

    · VUE2026 FOR 20% OFF!

    · May 19-21 2026

    Register

    Menu

    On this page

    On this page

    Sponsors

    Become a Sponsor

    Are you an LLM? You can read better optimized documentation at /guide/reusability/plugins.md
    for this page in Markdown format

    Plugins

    ​

    Introduction

    ​'
- source_sentence: 如何使用lue？
  sentences:
  - ':class

    ) to dynamically toggle classes:

    template

    <

    div

    :

    class

    =

    "

    { active: isActive }

    "

    ></

    div

    >

    The above syntax means the presence of the

    active

    class will be determined by the

    truthiness

    of the data property

    isActive

    .

    You can have multiple classes toggled by having more fields in the object. In
    addition, the

    :class

    directive can also co-exist with the plain

    class'
  - 'Reactivity in Depth | Vue.js

    Skip to content

    Vueconf 2026

    · Join us for all things

    Vue + AI

    · VUE2026 FOR 20% OFF!

    · May 19-21 2026

    Register

    Menu

    On this page

    On this page

    Sponsors

    Become a Sponsor

    Are you an LLM? You can read better optimized documentation at /guide/extras/reactivity-in-depth.md
    for this page in Markdown format

    Reactivity in Depth

    ​'
  - 'lue, similar to props:

    js

    ```

    // `value` will be "default value"

    // if no data matching "message" was provided

    const value = inject(''message'', ''default value'')

    ```'
- source_sentence: few things recommend 怎么用？
  sentences:
  - '```

    export default function DashboardLayout({ children }) {

    return (

    <div>

    <h2>My Dashboard</h2>

    {children}

    </div>

    )

    }

    ```


    pages/dashboard/index.js

    ```

    import DashboardLayout from ''../components/DashboardLayout''

    export default function Page() {

    return <p>My Page</p>

    }

    Page.getLayout = function getLayout(page) {

    return <DashboardLayout>{page}</DashboardLayout>

    }

    ```


    After

    Remove the

    Page.getLayout

    property from

    pages/dashboard/index.js

    and follow the

    steps for migrating pages

    to the

    app

    directory.

    app/dashboard/page.js

    ```

    export default function Page() {

    return <p>My Page</p>

    }

    ```


    Move the contents of

    DashboardLayout

    into a new

    Client Component

    to retain

    pages

    directory behavior.

    app/dashboard/DashboardLayout.js'
  - 'that value. For most dependencies, that’s the behavior you want.

    However, sometimes you’ll want to read the

    latest

    props and state from an Effect without “reacting” to them.

    For example, imagine you want to log the number of the items in the shopping cart
    for every page visit:

    function

    Page

    (

    {

    url

    ,

    shoppingCart

    }

    )

    {

    useEffect

    (

    (

    )

    =>

    {

    logVisit

    (

    url

    ,

    shoppingCart

    .

    length

    )

    ;'
  - 'e a few things we recommend looking extra at:

    Data Access Layer:

    Is there an established practice for an isolated Data Access Layer? Verify that
    database packages and environment variables are not imported outside the Data
    Access Layer.

    "use client"

    files:

    Are the Component props expecting private data? Are the type signatures overly
    broad?

    "use server"

    files:'
- source_sentence: 请解释react中的相关概念
  sentences:
  - 'errorInfo

    .

    componentStack

    ,

    }

    )

    ;

    }

    }

    ,

    }

    )

    ;

    The

    onCaughtError

    option is a function called with two arguments:

    The

    error

    that was thrown.

    An

    errorInfo

    object that contains the

    componentStack

    of the error.

    Together with

    onUncaughtError

    and

    onRecoverableError

    , you can can implement your own error reporting system:

    index.js

    reportError.js

    App.js

    index.js

    Reload

    Clear

    Fork

    import

    {'
  - 'actly

    the same object

    , as determined by a

    ===

    comparison.

    Usage

    Passing data deeply into the tree

    Call

    useContext

    at the top level of your component to read and subscribe to

    context.

    import

    {

    useContext

    }

    from

    ''react''

    ;

    function

    Button

    (

    )

    {

    const

    theme

    =

    useContext

    (

    ThemeContext

    )

    ;

    // ...

    useContext

    returns the

    context value

    for the

    context'
  - '```

    import Head from ''next/head''

    export default function Page() {

    return (

    <>

    <Head>

    <title>My page title</title>

    </Head>

    </>

    )

    }

    ```


    After:

    app/page.tsx

    TypeScript

    JavaScript

    TypeScript

    ```

    import type { Metadata } from ''next''

    export const metadata: Metadata = {

    title: ''My Page Title'',

    }

    export default function Page() {

    return ''...''

    }

    ```


    See all metadata options

    .'
pipeline_tag: sentence-similarity
library_name: sentence-transformers
metrics:
- cosine_accuracy
model-index:
- name: SentenceTransformer based on BAAI/bge-small-zh-v1.5
  results:
  - task:
      type: triplet
      name: Triplet
    dataset:
      name: Unknown
      type: unknown
    metrics:
    - type: cosine_accuracy
      value: 0.8199999928474426
      name: Cosine Accuracy
---

# SentenceTransformer based on BAAI/bge-small-zh-v1.5

This is a [sentence-transformers](https://www.SBERT.net) model finetuned from [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5). It maps sentences & paragraphs to a 512-dimensional dense vector space and can be used for retrieval.

## Model Details

### Model Description
- **Model Type:** Sentence Transformer
- **Base model:** [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5) <!-- at revision 7999e1d3359715c523056ef9478215996d62a620 -->
- **Maximum Sequence Length:** 512 tokens
- **Output Dimensionality:** 512 dimensions
- **Similarity Function:** Cosine Similarity
- **Supported Modality:** Text
<!-- - **Training Dataset:** Unknown -->
<!-- - **Language:** Unknown -->
<!-- - **License:** Unknown -->

### Model Sources

- **Documentation:** [Sentence Transformers Documentation](https://sbert.net)
- **Repository:** [Sentence Transformers on GitHub](https://github.com/huggingface/sentence-transformers)
- **Hugging Face:** [Sentence Transformers on Hugging Face](https://huggingface.co/models?library=sentence-transformers)

### Full Model Architecture

```
SentenceTransformer(
  (0): Transformer({'transformer_task': 'feature-extraction', 'modality_config': {'text': {'method': 'forward', 'method_output_name': 'last_hidden_state'}}, 'module_output_name': 'token_embeddings', 'architecture': 'BertModel'})
  (1): Pooling({'embedding_dimension': 512, 'pooling_mode': 'cls', 'include_prompt': True})
  (2): Normalize({})
)
```

## Usage

### Direct Usage (Sentence Transformers)

First install the Sentence Transformers library:

```bash
pip install -U sentence-transformers
```
Then you can load this model and run inference.
```python
from sentence_transformers import SentenceTransformer

# Download from the 🤗 Hub
model = SentenceTransformer("sentence_transformers_model_id")
# Run inference
sentences = [
    '请解释react中的相关概念',
    "actly\nthe same object\n, as determined by a\n===\ncomparison.\nUsage\nPassing data deeply into the tree\nCall\nuseContext\nat the top level of your component to read and subscribe to\ncontext.\nimport\n{\nuseContext\n}\nfrom\n'react'\n;\nfunction\nButton\n(\n)\n{\nconst\ntheme\n=\nuseContext\n(\nThemeContext\n)\n;\n// ...\nuseContext\nreturns the\ncontext value\nfor the\ncontext",
    'errorInfo\n.\ncomponentStack\n,\n}\n)\n;\n}\n}\n,\n}\n)\n;\nThe\nonCaughtError\noption is a function called with two arguments:\nThe\nerror\nthat was thrown.\nAn\nerrorInfo\nobject that contains the\ncomponentStack\nof the error.\nTogether with\nonUncaughtError\nand\nonRecoverableError\n, you can can implement your own error reporting system:\nindex.js\nreportError.js\nApp.js\nindex.js\nReload\nClear\nFork\nimport\n{',
]
embeddings = model.encode(sentences)
print(embeddings.shape)
# [3, 512]

# Get the similarity scores for the embeddings
similarities = model.similarity(embeddings, embeddings)
print(similarities)
# tensor([[1.0000, 0.0926, 0.1018],
#         [0.0926, 1.0000, 0.0437],
#         [0.1018, 0.0437, 1.0000]])
```
<!--
### Direct Usage (Transformers)

<details><summary>Click to see the direct usage in Transformers</summary>

</details>
-->

<!--
### Downstream Usage (Sentence Transformers)

You can finetune this model on your own dataset.

<details><summary>Click to expand</summary>

</details>
-->

<!--
### Out-of-Scope Use

*List how the model may foreseeably be misused and address what users ought not to do with the model.*
-->

## Evaluation

### Metrics

#### Triplet

* Evaluated with [<code>TripletEvaluator</code>](https://sbert.net/docs/package_reference/sentence_transformer/evaluation.html#sentence_transformers.sentence_transformer.evaluation.TripletEvaluator)

| Metric              | Value    |
|:--------------------|:---------|
| **cosine_accuracy** | **0.82** |

<!--
## Bias, Risks and Limitations

*What are the known or foreseeable issues stemming from this model? You could also flag here known failure cases or weaknesses of the model.*
-->

<!--
### Recommendations

*What are recommendations with respect to the foreseeable issues? For example, filtering explicit content.*
-->

## Training Details

### Training Dataset

#### Unnamed Dataset

* Size: 1,350 training samples
* Columns: <code>sentence_0</code>, <code>sentence_1</code>, and <code>sentence_2</code>
* Approximate statistics based on the first 1000 samples:
  |         | sentence_0                                                                        | sentence_1                                                                           | sentence_2                                                                           |
  |:--------|:----------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------|
  | type    | string                                                                            | string                                                                               | string                                                                               |
  | details | <ul><li>min: 5 tokens</li><li>mean: 11.91 tokens</li><li>max: 33 tokens</li></ul> | <ul><li>min: 19 tokens</li><li>mean: 123.32 tokens</li><li>max: 423 tokens</li></ul> | <ul><li>min: 23 tokens</li><li>mean: 125.58 tokens</li><li>max: 321 tokens</li></ul> |
* Samples:
  | sentence_0                   | sentence_1                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | sentence_2                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
  |:-----------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
  | <code>请解释nextjs中的相关概念</code> | <code>next.config.js: headers \| Next.js<br>Menu<br>Using App Router<br>Features available in /app<br>Latest Version<br>16.2.4<br>Configuration<br>next.config.js<br>headers<br>Copy page<br>headers<br>Last updated<br>April 10, 2026<br>Headers allow you to set custom HTTP headers on the response to an incoming request on a given path.<br>To set custom HTTP headers you can use the<br>headers<br>key in<br>next.config.js<br>:<br>next.config.js<br>```</code>                                  | <code>P attributes<br>http.method<br>http.status_code<br>Server HTTP attributes<br>http.route<br>http.target<br>next.span_name<br>next.span_type<br>next.route<br>render route (app) [next.route]<br>next.span_type<br>:<br>AppRender.getBodyResult<br>.<br>This span represents the process of rendering a route in the app router.<br>Attributes:<br>next.span_name<br>next.span_type<br>next.route<br>fetch [http.method] [http.url]<br>next.span_type<br>:</code>                                               |
  | <code>请解释react中的相关概念</code>  | <code>t managing loading states with Suspense.<br>Troubleshooting<br>My<br>lazy<br>component’s state gets reset unexpectedly<br>Do not declare<br>lazy<br>components<br>inside<br>other components:<br>import<br>{<br>lazy<br>}<br>from<br>'react'<br>;<br>function<br>Editor<br>(<br>)<br>{<br>// 🔴 Bad: This will cause all state to be reset on re-renders<br>const<br>MarkdownPreview<br>=<br>lazy<br>(<br>(<br>)<br>=><br>import<br>(<br>'./MarkdownPreview.js'<br>)<br>)<br>;<br>// ...<br>}</code> | <code>)<br>=><br>{<br>// ..<br>}<br>,<br>[<br>productId<br>,<br>referrer<br>]<br>)<br>;<br>console<br>.<br>log<br>(<br>[<br>productId<br>,<br>referrer<br>]<br>)<br>;<br>You can then right-click on the arrays from different re-renders in the console and select “Store as a global variable” for both of them. Assuming the first one got saved as<br>temp1<br>and the second one got saved as<br>temp2</code>                                                                                                  |
  | <code>如何使用return？</code>     | <code>l return the same object.<br>Caveats<br>You can mutate the<br>ref.current<br>property. Unlike state, it is mutable. However, if it holds an object that is used for rendering (for example, a piece of your state), then you shouldn’t mutate that object.<br>When you change the<br>ref.current</code>                                                                                                                                                                                             | <code>)<br>;<br>}<br>Usually you won’t need this unless you need to<br>pass a<br>key<br>to your<br>Fragment<br>.<br>Assigning multiple elements to a variable<br>Like any other element, you can assign Fragment elements to variables, pass them as props, and so on:<br>function<br>CloseDialog<br>(<br>)<br>{<br>const<br>buttons<br>=<br>(<br><<br>><br><<br>OKButton<br>/><br><<br>CancelButton<br>/><br></<br>><br>)<br>;<br>return<br>(<br><<br>AlertDialog<br>buttons<br>=<br>{<br>buttons<br>}<br>></code> |
* Loss: [<code>TripletLoss</code>](https://sbert.net/docs/package_reference/sentence_transformer/losses.html#tripletloss) with these parameters:
  ```json
  {
      "distance_metric": "TripletDistanceMetric.EUCLIDEAN",
      "triplet_margin": 5
  }
  ```

### Training Hyperparameters
#### Non-Default Hyperparameters

- `per_device_train_batch_size`: 16
- `per_device_eval_batch_size`: 16
- `multi_dataset_batch_sampler`: round_robin

#### All Hyperparameters
<details><summary>Click to expand</summary>

- `per_device_train_batch_size`: 16
- `num_train_epochs`: 3
- `max_steps`: -1
- `learning_rate`: 5e-05
- `lr_scheduler_type`: linear
- `lr_scheduler_kwargs`: None
- `warmup_steps`: 0
- `optim`: adamw_torch
- `optim_args`: None
- `weight_decay`: 0.0
- `adam_beta1`: 0.9
- `adam_beta2`: 0.999
- `adam_epsilon`: 1e-08
- `optim_target_modules`: None
- `gradient_accumulation_steps`: 1
- `average_tokens_across_devices`: True
- `max_grad_norm`: 1
- `label_smoothing_factor`: 0.0
- `bf16`: False
- `fp16`: False
- `bf16_full_eval`: False
- `fp16_full_eval`: False
- `tf32`: None
- `gradient_checkpointing`: False
- `gradient_checkpointing_kwargs`: None
- `torch_compile`: False
- `torch_compile_backend`: None
- `torch_compile_mode`: None
- `use_liger_kernel`: False
- `liger_kernel_config`: None
- `use_cache`: False
- `neftune_noise_alpha`: None
- `torch_empty_cache_steps`: None
- `auto_find_batch_size`: False
- `log_on_each_node`: True
- `logging_nan_inf_filter`: True
- `include_num_input_tokens_seen`: no
- `log_level`: passive
- `log_level_replica`: warning
- `disable_tqdm`: False
- `project`: huggingface
- `trackio_space_id`: None
- `trackio_bucket_id`: None
- `trackio_static_space_id`: None
- `per_device_eval_batch_size`: 16
- `prediction_loss_only`: True
- `eval_on_start`: False
- `eval_do_concat_batches`: True
- `eval_use_gather_object`: False
- `eval_accumulation_steps`: None
- `include_for_metrics`: []
- `batch_eval_metrics`: False
- `save_only_model`: False
- `save_on_each_node`: False
- `enable_jit_checkpoint`: False
- `push_to_hub`: False
- `hub_private_repo`: None
- `hub_model_id`: None
- `hub_strategy`: every_save
- `hub_always_push`: False
- `hub_revision`: None
- `load_best_model_at_end`: False
- `ignore_data_skip`: False
- `restore_callback_states_from_checkpoint`: False
- `full_determinism`: False
- `seed`: 42
- `data_seed`: None
- `use_cpu`: False
- `accelerator_config`: {'split_batches': False, 'dispatch_batches': None, 'even_batches': True, 'use_seedable_sampler': True, 'non_blocking': False, 'gradient_accumulation_kwargs': None}
- `parallelism_config`: None
- `dataloader_drop_last`: False
- `dataloader_num_workers`: 0
- `dataloader_pin_memory`: True
- `dataloader_persistent_workers`: False
- `dataloader_prefetch_factor`: None
- `remove_unused_columns`: True
- `label_names`: None
- `train_sampling_strategy`: random
- `length_column_name`: length
- `ddp_find_unused_parameters`: None
- `ddp_bucket_cap_mb`: None
- `ddp_broadcast_buffers`: False
- `ddp_static_graph`: None
- `ddp_backend`: None
- `ddp_timeout`: 1800
- `fsdp`: []
- `fsdp_config`: {'min_num_params': 0, 'xla': False, 'xla_fsdp_v2': False, 'xla_fsdp_grad_ckpt': False}
- `deepspeed`: None
- `debug`: []
- `skip_memory_metrics`: True
- `do_predict`: False
- `resume_from_checkpoint`: None
- `warmup_ratio`: None
- `local_rank`: -1
- `prompts`: None
- `batch_sampler`: batch_sampler
- `multi_dataset_batch_sampler`: round_robin
- `router_mapping`: {}
- `learning_rate_mapping`: {}

</details>

### Training Logs
| Epoch | Step | cosine_accuracy |
|:-----:|:----:|:---------------:|
| 1.0   | 85   | 0.8200          |


### Training Time
- **Training**: 12.6 seconds

### Framework Versions
- Python: 3.13.9
- Sentence Transformers: 5.4.1
- Transformers: 5.6.2
- PyTorch: 2.6.0+cu124
- Accelerate: 1.14.0
- Datasets: 4.8.5
- Tokenizers: 0.22.2

## Citation

### BibTeX

#### Sentence Transformers
```bibtex
@inproceedings{reimers-2019-sentence-bert,
    title = "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks",
    author = "Reimers, Nils and Gurevych, Iryna",
    booktitle = "Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing",
    month = "11",
    year = "2019",
    publisher = "Association for Computational Linguistics",
    url = "https://arxiv.org/abs/1908.10084",
}
```

#### TripletLoss
```bibtex
@misc{hermans2017defense,
    title={In Defense of the Triplet Loss for Person Re-Identification},
    author={Alexander Hermans and Lucas Beyer and Bastian Leibe},
    year={2017},
    eprint={1703.07737},
    archivePrefix={arXiv},
    primaryClass={cs.CV}
}
```

<!--
## Glossary

*Clearly define terms in order to be accessible across audiences.*
-->

<!--
## Model Card Authors

*Lists the people who create the model card, providing recognition and accountability for the detailed work that goes into its construction.*
-->

<!--
## Model Card Contact

*Provides a way for people who have updates to the Model Card, suggestions, or questions, to contact the Model Card authors.*
-->