# /data for the SQLite database. One task, one writer. Encrypted at rest; mounted with TLS and IAM authorization through
# an access point that pins uid/gid 1000 under /hrc.

resource "aws_security_group" "efs" {
  count       = local.app_enabled
  name        = "${var.app_name}-efs"
  description = "NFS from the HRC task only"
  vpc_id      = local.app_vpc_id
}

resource "aws_vpc_security_group_ingress_rule" "efs_from_task" {
  count                        = local.app_enabled
  security_group_id            = aws_security_group.efs[0].id
  referenced_security_group_id = aws_security_group.task[0].id
  ip_protocol                  = "tcp"
  from_port                    = 2049
  to_port                      = 2049
  description                  = "NFS from the HRC task"
}

resource "aws_efs_file_system" "data" {
  count     = local.app_enabled
  encrypted = true
  tags      = { Name = "${var.app_name}-data" }
}

resource "aws_efs_mount_target" "data" {
  for_each        = toset(local.app_subnet_ids)
  file_system_id  = aws_efs_file_system.data[0].id
  subnet_id       = each.value
  security_groups = [aws_security_group.efs[0].id]
}

resource "aws_efs_access_point" "data" {
  count          = local.app_enabled
  file_system_id = aws_efs_file_system.data[0].id

  posix_user {
    uid = 1000
    gid = 1000
  }

  root_directory {
    path = "/hrc"
    creation_info {
      owner_uid   = 1000
      owner_gid   = 1000
      permissions = "0750"
    }
  }
}

data "aws_iam_policy_document" "efs" {
  count = local.app_enabled
  statement {
    sid       = "DenyNonTls"
    effect    = "Deny"
    actions   = ["*"]
    resources = [aws_efs_file_system.data[0].arn]
    principals {
      type        = "*"
      identifiers = ["*"]
    }
    condition {
      test     = "Bool"
      variable = "aws:SecureTransport"
      values   = ["false"]
    }
  }

  statement {
    sid       = "AllowTaskRoleViaAccessPoint"
    actions   = ["elasticfilesystem:ClientMount", "elasticfilesystem:ClientWrite"]
    resources = [aws_efs_file_system.data[0].arn]
    principals {
      type        = "AWS"
      identifiers = [aws_iam_role.app_task[0].arn]
    }
    condition {
      test     = "StringEquals"
      variable = "elasticfilesystem:AccessPointArn"
      values   = [aws_efs_access_point.data[0].arn]
    }
  }
}

resource "aws_efs_file_system_policy" "data" {
  count          = local.app_enabled
  file_system_id = aws_efs_file_system.data[0].id
  policy         = data.aws_iam_policy_document.efs[0].json
}
