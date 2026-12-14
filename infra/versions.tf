terraform {
  required_version = ">= 1.10.0, < 2.0.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.6"
    }
  }

  # Local state by default (terraform.tfstate, gitignored). For shared state copy backend.tf.example to
  # backend.tf (also gitignored) and run terraform init -migrate-state.
}

provider "aws" {
  region = var.region

  default_tags {
    tags = {
      project    = "hrc-slm"
      managed_by = "terraform"
    }
  }
}

data "aws_caller_identity" "current" {}
data "aws_partition" "current" {}
