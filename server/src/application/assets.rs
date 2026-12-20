//! The asset library: presigned uploads straight to object storage, then a
//! HEAD check before an asset becomes usable in scenes.

use uuid::Uuid;

use super::Pipeline;
use super::error::{AppError, AppResult};
use crate::domain::asset::{
    Asset, object_key, sanitize_filename, validate_duration, validate_upload,
};
use crate::domain::types::{AssetKind, AssetStatus};

/// An asset with a short-lived preview URL.
#[derive(Debug, Clone)]
pub struct AssetView {
    pub asset: Asset,
    pub preview_url: String,
}

#[derive(Debug, Clone)]
pub struct UploadTicket {
    pub asset: AssetView,
    pub upload_url: String,
}

pub struct UploadRequest {
    pub filename: String,
    pub content_type: String,
    pub size_bytes: i64,
    pub kind: AssetKind,
}

impl Pipeline {
    pub async fn list_assets(&self) -> AppResult<Vec<AssetView>> {
        let assets = self.assets.list().await?;
        let mut views = Vec::with_capacity(assets.len());
        for asset in assets {
            views.push(self.asset_view(asset).await);
        }
        Ok(views)
    }

    /// Creates a `pending` asset and a presigned PUT that binds the declared
    /// content type and size.
    pub async fn request_upload(
        &self,
        actor: &str,
        request: UploadRequest,
    ) -> AppResult<UploadTicket> {
        // Used verbatim: the client must send exactly the signed value.
        let content_type = request.content_type;
        validate_upload(request.kind, &content_type, request.size_bytes)?;
        let filename = sanitize_filename(&request.filename)?;
        let id = self.ids.new_id();
        let key = object_key(id, &filename);
        let upload_url = self
            .storage
            .presign_put(
                &key,
                &content_type,
                request.size_bytes,
                self.settings.upload_url_ttl,
            )
            .await?;
        let asset = Asset {
            id,
            kind: request.kind,
            filename,
            content_type,
            size_bytes: request.size_bytes,
            object_key: key,
            status: AssetStatus::Pending,
            duration_s: None,
            created_by: actor.to_string(),
            created_at: self.clock.now(),
        };
        self.assets.insert(&asset).await?;
        Ok(UploadTicket {
            asset: self.asset_view(asset).await,
            upload_url,
        })
    }

    /// Checks that the object really landed in storage with the declared
    /// size, then marks the asset `ready`. Repeating it is harmless.
    pub async fn complete_upload(&self, id: Uuid, duration_s: Option<f64>) -> AppResult<AssetView> {
        let mut asset = self
            .assets
            .get(id)
            .await?
            .ok_or(AppError::NotFound("asset"))?;
        let duration_s = validate_duration(asset.kind, duration_s)?;
        let Some(meta) = self.storage.head(&asset.object_key).await? else {
            return Err(AppError::UploadMissing(
                "the file has not been uploaded yet".into(),
            ));
        };
        if meta.size_bytes != asset.size_bytes {
            return Err(AppError::Validation(format!(
                "the uploaded file has {} bytes, {} were declared",
                meta.size_bytes, asset.size_bytes
            )));
        }
        asset.status = AssetStatus::Ready;
        asset.duration_s = duration_s;
        self.assets.update(&asset).await?;
        Ok(self.asset_view(asset).await)
    }

    /// Soft delete: the row is hidden, the object stays in storage so tasks
    /// that already reference it keep rendering.
    pub async fn delete_asset(&self, actor: &str, id: Uuid) -> AppResult<()> {
        if self.assets.soft_delete(id, actor, self.clock.now()).await? {
            Ok(())
        } else {
            Err(AppError::NotFound("asset"))
        }
    }

    /// A preview URL, or an empty string when storage is unavailable.
    async fn asset_view(&self, asset: Asset) -> AssetView {
        let preview_url = match self
            .storage
            .presign_get(&asset.object_key, self.settings.preview_url_ttl)
            .await
        {
            Ok(url) => url,
            Err(error) => {
                tracing::debug!(%error, "no preview URL");
                String::new()
            }
        };
        AssetView { asset, preview_url }
    }
}
