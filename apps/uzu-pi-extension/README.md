# Uzu for Pi

Run local language models in Pi with uzu engine.

Requires macOS 27.0 or later on Apple silicon, Pi 1.7 or later, and Node.js 22.19 or newer.

## Install

```sh
pi install npm:@trymirai/uzu-pi-extension
```

## Use

Open `/model` and select a model under the `uzu` provider. Qwen3.8 27B Mirai Medium
Quantization is recommended. Models with fewer than 9 billion parameters, and models that
cannot call tools, are not listed.

A model that is on disk loads as soon as it is selected, while you type. One that is not,
which `/model` marks `(not downloaded)`, is downloaded by the first message sent to it; Esc
stops that download and keeps what it fetched. `/uzu model download` fetches a model ahead of
time, in the background.

Uzu manages downloaded models in its own cache. To use manually converted models, set
`LOCAL_PATH` to a model directory or a directory containing models before starting
Pi.

## Commands

```
/uzu stats [count]           show the speeds of the latest requests, 5 unless a count is given
/uzu model list              list the models and whether they are downloaded
/uzu model info [model]      show what a model can do and where it stands
/uzu model download [model]  download a model in the background
/uzu model pause [model]     stop a download, keeping what it fetched
/uzu model resume [model]    continue a paused download
/uzu model delete [model]    remove a model's files from this device
/uzu footer                  toggle the footer speed line
/uzu footer on               show the footer speed line
/uzu footer off              hide the footer speed line
```

`/uzu` alone lists them. A form given no model offers the ones it applies to; `info`
describes the session's model. Quitting Pi pauses running downloads.

## Settings

The footer choice is kept in `uzu.json` in Pi's agent directory (`~/.pi/agent`).

Sampling follows Pi's `samplingParams`, per request or per model in `models.json`. Uzu
takes `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty` and `seed`; what a
request leaves out keeps the model's own value.

```json
{
  "providers": {
    "uzu": {
      "modelOverrides": {
        "trymirai/Qwen3.8-27B-M": { "samplingParams": { "temperature": 0.6 } }
      }
    }
  }
}
```
