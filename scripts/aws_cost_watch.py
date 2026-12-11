"""List every billable hrc-slm-relevant AWS resource that is alive now, with an hourly-burn estimate. Read-only.

    AWS_PROFILE=llm_class uv run --group aws python scripts/aws_cost_watch.py [--json]

Checks us-east-1 and us-west-2: SageMaker endpoints (+ invocations in the last 15 min), in-progress training jobs,
Studio apps, notebook instances, inference components, and S3 bytes under the hrc-slm/ prefix. Prices are list-price
estimates (configs/cost.yaml / docs/aws-facts.md); reconcile against the AWS bill.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys

REGIONS = ("us-east-1", "us-west-2")
HOURLY = {"ml.g5.2xlarge": 1.52, "ml.g6e.xlarge": 1.86, "ml.g5.4xlarge": 2.03, "ml.t3.medium": 0.05}
S3_GB_MONTH = 0.023
BUCKETS = {"us-east-1": "sagemaker-us-east-1-175921209830", "us-west-2": "sagemaker-us-west-2-175921209830"}


def _price(instance: str | None) -> float:
    return HOURLY.get(instance or "", 0.0)


def scan(session) -> dict:
    now = dt.datetime.now(dt.UTC)
    out = {"time_utc": now.isoformat(timespec="seconds"), "resources": [], "hourly_usd": 0.0, "warnings": []}
    for region in REGIONS:
        sm = session.client("sagemaker", region_name=region)
        cw = session.client("cloudwatch", region_name=region)
        for ep in sm.list_endpoints(MaxResults=100)["Endpoints"]:
            name = ep["EndpointName"]
            desc = sm.describe_endpoint(EndpointName=name)
            cfg = sm.describe_endpoint_config(EndpointConfigName=desc["EndpointConfigName"])
            hourly = 0.0
            for v in cfg["ProductionVariants"]:
                count = next(
                    (
                        pv.get("CurrentInstanceCount", 1)
                        for pv in desc.get("ProductionVariants", [])
                        if pv["VariantName"] == v["VariantName"]
                    ),
                    v.get("InitialInstanceCount", 1),
                )
                hourly += _price(v.get("InstanceType")) * (count or 0)
            inv = cw.get_metric_statistics(
                Namespace="AWS/SageMaker",
                MetricName="Invocations",
                Dimensions=[
                    {"Name": "EndpointName", "Value": name},
                    {"Name": "VariantName", "Value": "AllTraffic"},
                ],
                StartTime=now - dt.timedelta(minutes=15),
                EndTime=now,
                Period=900,
                Statistics=["Sum"],
            )["Datapoints"]
            calls = int(sum(d["Sum"] for d in inv))
            age_h = (now - desc["CreationTime"]).total_seconds() / 3600
            out["resources"].append(
                {
                    "kind": "endpoint",
                    "region": region,
                    "name": name,
                    "status": desc["EndpointStatus"],
                    "hourly_usd": round(hourly, 2),
                    "age_h": round(age_h, 2),
                    "invocations_15m": calls,
                    "spent_so_far_usd": round(hourly * age_h, 2),
                }
            )
            out["hourly_usd"] += hourly
            if calls == 0 and desc["EndpointStatus"] == "InService" and age_h > 0.25:
                out["warnings"].append(f"endpoint {name} ({region}) idle for 15 min at about ${hourly:.2f}/h")
        for j in sm.list_training_jobs(StatusEquals="InProgress", MaxResults=50)["TrainingJobSummaries"]:
            d = sm.describe_training_job(TrainingJobName=j["TrainingJobName"])
            inst = d["ResourceConfig"]["InstanceType"]
            h = _price(inst) * d["ResourceConfig"]["InstanceCount"]
            out["resources"].append(
                {
                    "kind": "training_job",
                    "region": region,
                    "name": j["TrainingJobName"],
                    "status": d.get("SecondaryStatus"),
                    "hourly_usd": round(h, 2),
                }
            )
            out["hourly_usd"] += h
        for app in sm.list_apps(MaxResults=100).get("Apps", []):
            if app["Status"] in ("Deleted", "Failed"):
                continue
            inst = (app.get("ResourceSpec") or {}).get("InstanceType")
            h = _price(inst)
            out["resources"].append(
                {
                    "kind": "studio_app",
                    "region": region,
                    "name": app.get("AppName"),
                    "space": app.get("SpaceName"),
                    "status": app["Status"],
                    "instance": inst,
                    "hourly_usd": round(h, 2),
                }
            )
            out["hourly_usd"] += h
            out["warnings"].append(f"Studio app {app.get('AppName')} ({region}) is {app['Status']}")
        for nb in sm.list_notebook_instances(MaxResults=100).get("NotebookInstances", []):
            if nb["NotebookInstanceStatus"] in ("Stopped", "Deleting", "Failed"):
                continue
            h = _price(nb.get("InstanceType"))
            out["resources"].append(
                {
                    "kind": "notebook",
                    "region": region,
                    "name": nb["NotebookInstanceName"],
                    "status": nb["NotebookInstanceStatus"],
                    "hourly_usd": round(h, 2),
                }
            )
            out["hourly_usd"] += h
            out["warnings"].append(f"notebook {nb['NotebookInstanceName']} ({region}) is running")
        try:
            for ic in sm.list_inference_components(MaxResults=100).get("InferenceComponents", []):
                out["resources"].append(
                    {
                        "kind": "inference_component",
                        "region": region,
                        "name": ic["InferenceComponentName"],
                        "status": ic["InferenceComponentStatus"],
                    }
                )
        except sm.exceptions.ClientError as e:  # older APIs / permissions
            out["warnings"].append(f"could not list inference components in {region}: {e}")
        s3 = session.client("s3", region_name=region)
        total = 0
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKETS[region], Prefix="hrc-slm/"):
            total += sum(o["Size"] for o in page.get("Contents", []))
        gb = total / 1e9
        out["resources"].append(
            {
                "kind": "s3",
                "region": region,
                "name": f"s3://{BUCKETS[region]}/hrc-slm/",
                "gb": round(gb, 1),
                "monthly_usd": round(gb * S3_GB_MONTH, 2),
            }
        )
    out["hourly_usd"] = round(out["hourly_usd"], 2)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    import boto3

    r = scan(boto3.Session())
    if a.json:
        print(json.dumps(r, indent=2, default=str))
        return 0
    print(f"{r['time_utc']}  live burn about ${r['hourly_usd']:.2f}/h")
    for x in r["resources"]:
        print("  " + "  ".join(f"{k}={v}" for k, v in x.items()))
    for w in r["warnings"]:
        print("  WARNING: " + w)
    return 0


if __name__ == "__main__":
    sys.exit(main())
