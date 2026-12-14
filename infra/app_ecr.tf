resource "aws_ecr_repository" "app" {
  count                = local.app_enabled
  name                 = var.app_name
  image_tag_mutability = "MUTABLE" # latest moves; the sha tag is the reproducible handle
  force_delete         = true      # teardown removes the images too: they are rebuilt by scripts/push_hrc_image.sh

  image_scanning_configuration {
    scan_on_push = true
  }

  encryption_configuration {
    encryption_type = "AES256"
  }
}

resource "aws_ecr_lifecycle_policy" "app" {
  count      = local.app_enabled
  repository = aws_ecr_repository.app[0].name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep the last 5 images"
      selection = {
        tagStatus   = "any"
        countType   = "imageCountMoreThan"
        countNumber = 5
      }
      action = { type = "expire" }
    }]
  })
}
